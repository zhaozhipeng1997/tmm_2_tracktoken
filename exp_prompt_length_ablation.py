#!/usr/bin/env python3
"""
Temporal Grounding Decay: Controlled Prompt-Length Ablation
  Controls semantic equivalence, varies only prompt length.
  For the same task (COCO captioning), uses three versions:
    Short (5-6 words):   "Describe this image."
    Medium (15-18 words): "Please take a close look at this photograph and describe
                        everything you can see in detail."
    Long (30-35 words):   "Please carefully observe this photograph and provide a
                        comprehensive and detailed description of all visible
                        elements, including objects, people, colors, lighting,
                        spatial relationships, and the overall scene composition."

  For each length, In LLaVA-1.5 Measured on:
    1. Δ_t early/late mean, decline
    2. Per-step trajectory
    3. CHAIR Evaluate (Hallucination rate + Sentence length)

Usage:
  python exp_prompt_length_ablation.py --num_samples 500
  python exp_prompt_length_ablation.py --num_samples 500 --skip_generation
"""

import torch, sys, json, os, argparse, random
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from config import LLAVA_15_7B_HF, COCO_VAL2014, COCO_ANNOTATIONS_ROOT

OUT_DIR = REPO_ROOT / "results" / "prompt_length_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Three length-level prompts ──
PROMPTS = {
    "short":  "Describe this image.",
    "medium": "Please take a close look at this photograph and describe everything you can see in detail.",
    "long": (
        "Please carefully observe this photograph and provide a comprehensive "
        "and detailed description of all visible elements, including objects, "
        "people, colors, lighting, spatial relationships, and the overall scene "
        "composition."
    ),
}

# Verify token counts (LLaVA tokenizer)
PROMPT_TOKEN_COUNTS = {}  # populated at runtime

def load_llava():
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    model = LlavaForConditionalGeneration.from_pretrained(
        LLAVA_15_7B_HF, torch_dtype=torch.float16,
        attn_implementation="sdpa", device_map="auto"
    ).eval()
    processor = AutoProcessor.from_pretrained(LLAVA_15_7B_HF)
    return model, processor

def generate_one(model, processor, img_path, prompt, max_new=256):
    """
    Generate caption with beam search (K=3), post-hoc F/C dual-path Δ_t.
    Same as LLaVA path in run_trajectory_1k.py.
    """
    img = Image.open(img_path).convert('RGB')
    fact_text = f"USER: <image>\n{prompt}\nASSISTANT:"
    fact_inputs = processor(text=fact_text, images=img, return_tensors="pt").to(model.device)

    # ── Step 1: Generate ──
    with torch.inference_mode():
        gen_out = model.generate(
            **fact_inputs, max_new_tokens=max_new,
            num_beams=3, do_sample=False,
            return_dict_in_generate=True, output_scores=False)
    gen_ids = gen_out.sequences[0]
    prompt_len = fact_inputs.input_ids.shape[1]
    gen_tokens = gen_ids[prompt_len:]
    num_tokens = len(gen_tokens)

    if num_tokens == 0:
        return {
            'delta_trajectory': [], 'num_tokens': 0, 'avg_delta': 0.0,
            'early_mean': 0.0, 'late_mean': 0.0, 'decline': 0.0,
            'caption': '', 'gen_token_count': 0,
            'image_id': Path(img_path).stem,
        }

    # ── Step 2: Post-hoc F/C ──
    full_f_ids = gen_ids.unsqueeze(0)
    full_f_mask = torch.ones_like(full_f_ids)

    # Counterfactual
    prompt_text = processor.decode(gen_ids[:prompt_len], skip_special_tokens=True)
    prompt_no_image = prompt_text.replace("<image>", "").replace("\n", " ").strip()
    cf_text = f"USER: {prompt_no_image}\nASSISTANT:"
    cf_inputs = processor(text=cf_text, images=None, return_tensors="pt").to(model.device)
    full_c_ids = torch.cat([cf_inputs.input_ids, gen_tokens.unsqueeze(0)], dim=1)
    full_c_mask = torch.ones_like(full_c_ids)
    cf_prompt_len = cf_inputs.input_ids.shape[1]

    with torch.inference_mode():
        f_out = model(input_ids=full_f_ids, attention_mask=full_f_mask, pixel_values=fact_inputs.pixel_values)
        c_out = model(input_ids=full_c_ids, attention_mask=full_c_mask)

    f_lp = torch.log_softmax(f_out.logits[0].float(), dim=-1)
    c_lp = torch.log_softmax(c_out.logits[0].float(), dim=-1)

    delta = []
    for t_idx, token_id in enumerate(gen_tokens):
        f_pred_pos = prompt_len - 1 + t_idx
        c_pred_pos = cf_prompt_len - 1 + t_idx
        if (0 <= f_pred_pos < f_lp.shape[0] and 0 <= c_pred_pos < c_lp.shape[0]):
            delta.append(float(
                f_lp[f_pred_pos, token_id.item()].item() -
                c_lp[c_pred_pos, token_id.item()].item()))
        else:
            delta.append(0.0)

    caption = processor.decode(gen_tokens, skip_special_tokens=True).strip()
    mid = num_tokens // 2
    early = delta[:mid] if mid > 0 else [0]
    late = delta[mid:] if mid < num_tokens else [0]

    return {
        'delta_trajectory': delta,
        'num_tokens': num_tokens,
        'avg_delta': float(np.mean(delta)) if delta else 0.0,
        'early_mean': float(np.mean(early)) if early else 0.0,
        'late_mean': float(np.mean(late)) if late else 0.0,
        'decline': float(np.mean(early) - np.mean(late)) if early and late else 0.0,
        'caption': caption,
        'gen_token_count': num_tokens,
        'image_id': Path(img_path).stem,
    }

def run_chair_eval(level, results):
    """Run CHAIR evaluation on results at a given prompt length level."""
    from common_utils.chair_eval import CHAIR

    evaluator = CHAIR(COCO_ANNOTATIONS_ROOT)
    temp_file = OUT_DIR / f"_temp_chair_{level}.jsonl"

    with open(temp_file, 'w') as f:
        for r in results:
            # CHAIR expects integer COCO image ID, but our image_id is a string
            # like "COCO_val2014_000000550864" → extract "550864" as int
            raw_id = str(r['image_id'])
            try:
                coco_int_id = int(raw_id.replace('COCO_val2014_', '').lstrip('0') or '0')
            except ValueError:
                coco_int_id = raw_id  # fallback
            json.dump({"image_id": coco_int_id, "caption": r['caption']}, f)
            f.write('\n')

    cap_dict = evaluator.compute_chair(str(temp_file), "image_id", "caption")

    if os.path.exists(temp_file):
        os.remove(temp_file)

    chair_s = []
    chair_i = []
    for sent in cap_dict.get('sentences', []):
        chair_s.append(sent['metrics'].get('CHAIRs', 0))
        chair_i.append(sent['metrics'].get('CHAIRi', 0))

    return {
        'CHAIRs_mean': float(np.mean(chair_s)) if chair_s else 0,
        'CHAIRi_mean': float(np.mean(chair_i)) if chair_i else 0,
        'num_sentences': len(chair_s),
        'captions_with_hall': sum(1 for c in chair_s if c > 0),
    }

def compute_percentile_bootstrap(data, metric_fn, n_bootstrap=1000, alpha=0.05):
    """Percentile bootstrap CI for a metric function."""
    np.random.seed(42)
    estimates = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=len(data), replace=True)
        estimates.append(metric_fn(sample))
    lo = np.percentile(estimates, 100 * alpha / 2)
    hi = np.percentile(estimates, 100 * (1 - alpha / 2))
    return np.mean(estimates), lo, hi

def analyze_results(all_results):
    """Generate comparison statistics and visualizations."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['mathtext.fontset'] = 'stix'

    levels = list(PROMPTS.keys())  # ['short', 'medium', 'long']
    colors = {'short': '#4472C4', 'medium': '#ED7D31', 'long': '#70AD47'}

    print(f"\n{'='*70}")
    print(f"  📊 Prompt Length Ablation Analysis: Δ_t Trajectory")
    print(f"{'='*70}")

    # Report actual prompt token counts
    print(f"\n  Prompt Token Counts (LLaVA tokenizer, full format):")
    for level in levels:
        if PROMPT_TOKEN_COUNTS:
            print(f"    {level}: {PROMPT_TOKEN_COUNTS.get(level, '?')} tokens")
        else:
            words = len(PROMPTS[level].split())
            print(f"    {level}: ~{words} words")

    # ── Table 1: Aggregate statistics ──
    print(f"\n  {'Level':<10s} {'N':>5s} {'Gen Tokens':>12s} "
          f"{'Early Δ̄':>10s} {'Late Δ̄':>10s} {'Decline':>10s} {'Avg Δ̄':>10s}")
    print(f"  {'─'*70}")

    per_step_data = {}
    for level in levels:
        results = all_results[level]

        early_means = [r.get('early_mean', 0) for r in results]
        late_means = [r.get('late_mean', 0) for r in results]
        declines = [r.get('decline', 0) for r in results]
        avg_deltas = [r.get('avg_delta', 0) for r in results]
        token_lens = [r.get('gen_token_count', 0) for r in results]

        em = np.mean(early_means); lm = np.mean(late_means)
        dm = np.mean(declines); am = np.mean(avg_deltas)
        tl = np.mean(token_lens)

        print(f"  {level:<10s} {len(results):>5d} {tl:>12.1f} "
              f"{em:>+10.4f} {lm:>+10.4f} {dm:>+10.4f} {am:>+10.4f}")

        # Bootstrap CI for decline
        if len(declines) >= 10:
            _, lo, hi = compute_percentile_bootstrap(np.array(declines), np.mean)
            print(f"    Decline bootstrap 95% CI: [{lo:+.4f}, {hi:+.4f}]")

        # Per-step aligned data
        max_len = 80
        step_bins = {i: [] for i in range(max_len)}
        for r in results:
            traj = r.get('delta_trajectory', [])
            for i, val in enumerate(traj[:max_len]):
                step_bins[i].append(val)
        per_step_data[level] = {
            i: (np.mean(vals), np.std(vals) / max(1, np.sqrt(len(vals))))
            for i, vals in step_bins.items() if len(vals) >= 5
        }

    # ── Table 2: Paired difference tests ──
    print(f"\n  {'─'*70}")
    print(f"  Paired Decline Differences (same image set)")
    print(f"  {'─'*70}")

    def get_decline(r):
        return r.get('decline', 0)

    comparisons = [("short", "medium"), ("medium", "long"), ("short", "long")]
    for a, b in comparisons:
        if a not in all_results or b not in all_results:
            continue
        map_a = {r['image_id']: r for r in all_results[a]}
        map_b = {r['image_id']: r for r in all_results[b]}
        common = set(map_a) & set(map_b)
        a_dec = [get_decline(map_a[i]) for i in common]
        b_dec = [get_decline(map_b[i]) for i in common]
        diffs = [ad - bd for ad, bd in zip(a_dec, b_dec)]

        if len(diffs) >= 5:
            import math
            md = np.mean(diffs)
            sd = np.std(diffs, ddof=1)
            t_stat = md / (sd / math.sqrt(len(diffs))) if sd > 0 else 0
            d_cohen = md / sd if sd > 0 else 0

            # Also check generated token count differences (prompt length may affect output length)
            a_lens = [map_a[i].get('gen_token_count', 0) for i in common]
            b_lens = [map_b[i].get('gen_token_count', 0) for i in common]
            len_diff = np.mean(a_lens) - np.mean(b_lens)

            print(f"  {a} vs {b}: n={len(diffs)}, decline_diff={md:+.4f}, "
                  f"t={t_stat:.2f}, d={d_cohen:.3f}, "
                  f"gen_len_diff={len_diff:.1f} tokens")

    # ── Table 3: CHAIR evaluation (if chair_eval is available) ──
    try:
        print(f"\n  {'─'*70}")
        print(f"  CHAIR Hallucination Metrics")
        print(f"  {'─'*70}")
        print(f"  {'Level':<10s} {'CHAIRs':>10s} {'CHAIRi':>10s} {'N Caps':>8s}")

        for level in levels:
            chair = run_chair_eval(level, all_results[level])
            print(f"  {level:<10s} {chair['CHAIRs_mean']:>10.4f} "
                  f"{chair['CHAIRi_mean']:>10.4f} {chair['num_sentences']:>8d}")
    except Exception as e:
        print(f"\n  [NOTE] CHAIR eval failed: {e} -- skipping (not critical for this experiment).")

    # ── Figure 1: Per-step Δ_t trajectory ──
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for level in levels:
        data = per_step_data[level]
        steps = sorted(data.keys())
        means = [data[s][0] for s in steps]
        color = colors[level]
        label = f"{level} ({len(PROMPTS[level].split())} words)"
        ax.plot(steps, means, color=color, linewidth=2, label=label, alpha=0.85)
        # CI band for medium only (avoid cluttering)
        if level == "medium":
            stds = [data[s][1] for s in steps]
            upper = [m + s for m, s in zip(means, stds)]
            lower = [m - s for m, s in zip(means, stds)]
            ax.fill_between(steps, lower, upper, color=color, alpha=0.08)

    ax.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Generation Step (token index)', fontsize=13)
    ax.set_ylabel('Mean Δ_t', fontsize=13)
    ax.set_title('Effect of Prompt Length on Δ_t Trajectory', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)
    plt.tight_layout(pad=2.0)
    fig_path = OUT_DIR / "prompt_length_trajectory.pdf"
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Trajectory plot: {fig_path}")

    # ── Figure 2: Decline bar chart ──
    fig2, ax2 = plt.subplots(figsize=(6, 4.5))
    decline_means = [np.mean([r.get('decline', 0) for r in all_results[l]]) for l in levels]
    decline_stds = [np.std([r.get('decline', 0) for r in all_results[l]], ddof=1) /
                    max(1, np.sqrt(len(all_results[l]))) for l in levels]
    bar_colors = [colors[l] for l in levels]
    bars = ax2.bar(range(len(levels)), decline_means, yerr=decline_stds,
                   color=bar_colors, capsize=8, width=0.5)
    ax2.set_xticks(range(len(levels)))
    ax2.set_xticklabels([f"{l}\n({len(PROMPTS[l].split())} words)" for l in levels], fontsize=10)
    ax2.set_ylabel('Early−Late Δ_t Decline', fontsize=13)
    ax2.set_title('Δ_t Decline by Prompt Length', fontsize=14)
    ax2.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, decline_means):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                 f'{val:.4f}', ha='center', fontsize=10)
    plt.tight_layout(pad=2.0)
    fig2_path = OUT_DIR / "prompt_length_decline.pdf"
    fig2.savefig(fig2_path, dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print(f"  Decline plot: {fig2_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--skip_generation", action="store_true")
    parser.add_argument("--levels", type=str, default="short,medium,long")
    args = parser.parse_args()

    levels = [l.strip() for l in args.levels.split(',')]

    if args.skip_generation:
        all_results = {}
        for level in levels:
            p = OUT_DIR / f"promptlen_{level}.json"
            if p.exists():
                with open(p) as f:
                    all_results[level] = json.load(f)
                print(f"  Loaded: {p} ({len(all_results[level])} records)")
        if not all_results:
            print("No existing data found. Run without --skip_generation first.")
            return
    else:
        # Check which levels already have full data
        levels_to_run = []
        for level in levels:
            p = OUT_DIR / f"promptlen_{level}.json"
            if p.exists():
                with open(p) as f:
                    existing = json.load(f)
                if len(existing) >= args.num_samples:
                    print(f"  ✅ promptlen_{level}.json already has {len(existing)} records (>= {args.num_samples}), skipping")
                    continue
                else:
                    print(f"  ⚠ promptlen_{level}.json has only {len(existing)} records, regenerating")
            levels_to_run.append(level)

        if not levels_to_run:
            print("All prompt lengths already have sufficient data. Loading from disk...")
            for level in levels:
                p = OUT_DIR / f"promptlen_{level}.json"
                with open(p) as f:
                    all_results[level] = json.load(f)
            analyze_results(all_results)
            return

        print(f"Prompt levels to generate: {levels_to_run}")
        print(f"Num samples: {args.num_samples}")
        print("Loading LLaVA-1.5-7B ...")
        model, processor = load_llava()

        # Compute actual prompt token counts
        for level in levels:
            prompt = PROMPTS[level]
            fact_text = f"USER: <image>\n{prompt}\nASSISTANT:"
            inputs = processor(text=fact_text, images=None, return_tensors="pt")
            PROMPT_TOKEN_COUNTS[level] = inputs.input_ids.shape[1]
            print(f"  {level}: {len(prompt.split())} words → {PROMPT_TOKEN_COUNTS[level]} tokens (full format)")

        coco_dir = Path(COCO_VAL2014)
        all_imgs = sorted(coco_dir.glob("*.jpg"))
        random.seed(42)
        selected = random.sample(all_imgs, min(args.num_samples, len(all_imgs)))

        all_results = {}
        # Load already-complete levels
        for level in levels:
            if level not in levels_to_run:
                p = OUT_DIR / f"promptlen_{level}.json"
                with open(p) as f:
                    all_results[level] = json.load(f)

        # Generate only missing levels
        for level in levels_to_run:
            prompt = PROMPTS[level]
            results = []
            for img_path in tqdm(selected, desc=f"  {level}"):
                try:
                    r = generate_one(model, processor, str(img_path), prompt)
                    results.append(r)
                except Exception as e:
                    print(f"  [WARN] {img_path.stem} / {level}: {e}")

            out_path = OUT_DIR / f"promptlen_{level}.json"
            with open(out_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"  Saved: {out_path} ({len(results)} samples)")
            all_results[level] = results

        del model, processor
        torch.cuda.empty_cache()

    analyze_results(all_results)
    print(f"\n✅ Results saved in: {OUT_DIR}/")

if __name__ == "__main__":
    main()
