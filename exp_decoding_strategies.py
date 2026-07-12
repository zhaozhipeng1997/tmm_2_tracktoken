#!/usr/bin/env python3
"""
Temporal Grounding Decay: Decoding Strategy Robustness
==================================================
REUSE: diagnostic_raw_llava.json (N=1000, beam K=3) → reused as beam condition
NEW:   generate only greedy + nucleus strategy data
MERGE: combine all three strategies for analysis

Usage:
  python exp_decoding_strategies.py --num_samples 500
         → loads existing beam data, runs only greedy + nucleus
  python exp_decoding_strategies.py --skip_generation
         → analyze existing data only (including beam loaded from diagnostic_raw)

Output: results/decoding_strategies/
"""

import torch, sys, json, os, argparse, random
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from config import LLAVA_15_7B_HF, COCO_VAL2014

OUT_DIR = REPO_ROOT / "results" / "decoding_strategies"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DIAG_DIR = REPO_ROOT / "results" / "diagnostic"

STRATEGIES = {
    "beam":    {"num_beams": 3, "do_sample": False, "temperature": 1.0, "top_p": None},
    "greedy":  {"num_beams": 1, "do_sample": False, "temperature": 1.0, "top_p": None},
    "nucleus": {"num_beams": 1, "do_sample": True,  "temperature": 1.0, "top_p": 0.9},
}

def load_llava():
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    model = LlavaForConditionalGeneration.from_pretrained(
        LLAVA_15_7B_HF, torch_dtype=torch.float16,
        attn_implementation="sdpa", device_map="auto"
    ).eval()
    processor = AutoProcessor.from_pretrained(LLAVA_15_7B_HF)
    return model, processor

def convert_diagnostic_to_decoding_format(diag_data):
    """Convert diagnostic_raw_llava.json format to decoding experiment format."""
    converted = []
    for r in diag_data:
        traj = r.get('delta_trajectory', [])
        n = len(traj)
        mid = n // 2
        early = traj[:mid] if mid > 0 else [0]
        late = traj[mid:] if mid < n else [0]
        converted.append({
            'delta_trajectory': traj,
            'num_tokens': n,
            'avg_delta': float(np.mean(traj)) if traj else 0.0,
            'early_mean': float(np.mean(early)) if early else 0.0,
            'late_mean': float(np.mean(late)) if late else 0.0,
            'decline': float(np.mean(early) - np.mean(late)) if early and late else 0.0,
            'caption': ' '.join(r.get('generated_text', [])),
            'gen_token_count': n,
            'image_id': r.get('image_id', ''),
        })
    return converted

def load_beam_from_diagnostic():
    """Load beam data from existing diagnostic_raw_llava.json."""
    diag_path = DIAG_DIR / "diagnostic_raw_llava.json"
    if not diag_path.exists():
        print(f"  ⚠ diagnostic_raw_llava.json not found, cannot reuse beam data")
        return None
    with open(diag_path) as f:
        diag_data = json.load(f)
    beam_data = convert_diagnostic_to_decoding_format(diag_data)
    print(f"  ✅ Reusing diagnostic_raw_llava.json: N={len(beam_data)} (beam K=3)")
    return beam_data

def generate_one(model, processor, img_path, prompt, strategy_cfg, max_new=256):
    """Generate captions with specified decoding strategy, compute Δ_t via post-hoc F/C dual-path."""
    img = Image.open(img_path).convert('RGB')
    fact_text = f"USER: <image>\n{prompt}\nASSISTANT:"
    fact_inputs = processor(text=fact_text, images=img, return_tensors="pt").to(model.device)

    gen_kwargs = {
        "max_new_tokens": max_new,
        "return_dict_in_generate": True,
        "output_scores": False,
        **{k: v for k, v in strategy_cfg.items() if v is not None},
    }
    with torch.inference_mode():
        gen_out = model.generate(**fact_inputs, **gen_kwargs)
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

    # Post-hoc F/C
    full_f_ids = gen_ids.unsqueeze(0)
    full_f_mask = torch.ones_like(full_f_ids)
    cf_text = f"USER: {prompt}\nASSISTANT:"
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
            delta.append(float(f_lp[f_pred_pos, token_id.item()].item() -
                               c_lp[c_pred_pos, token_id.item()].item()))
        else:
            delta.append(0.0)

    caption = processor.decode(gen_tokens, skip_special_tokens=True).strip()
    mid = num_tokens // 2
    early = delta[:mid] if mid > 0 else [0]
    late = delta[mid:] if mid < num_tokens else [0]

    return {
        'delta_trajectory': delta, 'num_tokens': num_tokens,
        'avg_delta': float(np.mean(delta)) if delta else 0.0,
        'early_mean': float(np.mean(early)) if early else 0.0,
        'late_mean': float(np.mean(late)) if late else 0.0,
        'decline': float(np.mean(early) - np.mean(late)) if early and late else 0.0,
        'caption': caption, 'gen_token_count': num_tokens,
        'image_id': Path(img_path).stem,
    }

def generate_new_strategies(model, processor, num_samples, strategies_to_run):
    """Generate data for missing strategies."""
    coco_dir = Path(COCO_VAL2014)
    all_imgs = sorted(coco_dir.glob("*.jpg"))
    random.seed(42)
    selected = random.sample(all_imgs, min(num_samples, len(all_imgs)))
    prompt = "Please describe this image in detail."

    new_results = {}
    for sname in strategies_to_run:
        cfg = STRATEGIES[sname]
        results = []
        for img_path in tqdm(selected, desc=f"  {sname}"):
            try:
                r = generate_one(model, processor, str(img_path), prompt, cfg)
                results.append(r)
            except Exception as e:
                print(f"  [WARN] {img_path.stem}/{sname}: {e}")

        out_path = OUT_DIR / f"decoding_{sname}.json"
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  Saved: {out_path} ({len(results)} samples)")
        new_results[sname] = results
    return new_results

def analyze_results(all_results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['mathtext.fontset'] = 'stix'

    print(f"\n{'='*70}")
    print(f"  Decoding Strategy Comparison: Delta_t Trajectory")
    print(f"{'='*70}")

    colors = {'beam': '#4472C4', 'greedy': '#ED7D31', 'nucleus': '#70AD47'}

    # ── Table 1: Aggregate ──
    print(f"\n  {'Strategy':<12s} {'N':>6s} {'Tok/seq':>9s} "
          f"{'Early D':>10s} {'Late D':>10s} {'Decline':>10s} {'Mean D':>10s}")
    print(f"  {'─'*70}")
    per_step = {}

    for sname in sorted(all_results.keys()):
        results = all_results[sname]
        early_m = np.mean([r.get('early_mean', 0) for r in results])
        late_m  = np.mean([r.get('late_mean', 0) for r in results])
        dec_m   = np.mean([r.get('decline', 0) for r in results])
        avg_m   = np.mean([r.get('avg_delta', 0) for r in results])
        tok_m   = np.mean([r.get('gen_token_count', r.get('num_tokens', 0)) for r in results])
        print(f"  {sname:<12s} {len(results):>6d} {tok_m:>9.1f} "
              f"{early_m:>+10.4f} {late_m:>+10.4f} {dec_m:>+10.4f} {avg_m:>+10.4f}")

        # Per-step
        max_len = 80
        step_bins = {i: [] for i in range(max_len)}
        for r in results:
            traj = r.get('delta_trajectory', [])
            for i, val in enumerate(traj[:max_len]):
                step_bins[i].append(val)
        per_step[sname] = {
            i: (np.mean(vals), np.std(vals)/max(1, np.sqrt(len(vals))))
            for i, vals in step_bins.items() if len(vals) >= 5
        }

    # ── Table 2: Paired differences ──
    print(f"\n  {'─'*70}")
    print(f"  Paired Decline Differences (shared image set)")
    print(f"  {'─'*70}")
    for a, b in [("beam","greedy"), ("beam","nucleus"), ("greedy","nucleus")]:
        if a not in all_results or b not in all_results:
            continue
        map_a = {r['image_id']: r for r in all_results[a]}
        map_b = {r['image_id']: r for r in all_results[b]}
        common = set(map_a) & set(map_b)
        if len(common) < 20:
            print(f"  {a} vs {b}: only {len(common)} shared -- skipping paired test")
            continue
        diffs = [map_a[i].get('decline',0) - map_b[i].get('decline',0) for i in common]
        if diffs:
            import math
            md = np.mean(diffs); sd = np.std(diffs, ddof=1)
            t = md/(sd/math.sqrt(len(diffs))) if sd > 0 else 0
            d_c = md/sd if sd > 0 else 0
            print(f"  {a} vs {b}: n={len(diffs)}, Δdecline={md:+.4f}, t={t:.2f}, Cohen_d={d_c:.3f}")

    # ── Per-step trajectory plot ──
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for sname in per_step:
        data = per_step[sname]
        steps = sorted(data.keys())
        means = [data[s][0] for s in steps]
        ax.plot(steps, means, color=colors.get(sname, '#333'), linewidth=2, label=sname)
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Generation Step (token index)', fontsize=13)
    ax.set_ylabel('Mean Delta_t', fontsize=13)
    ax.set_title('Effect of Decoding Strategy on Delta_t Trajectory', fontsize=14)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.2)
    plt.tight_layout(pad=2.0)
    fig_path = OUT_DIR / "decoding_strategy_comparison.pdf"
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig); print(f"\n  Trajectory plot: {fig_path}")

    # ── Decline bar chart ──
    fig2, ax2 = plt.subplots(figsize=(6, 4.5))
    snames = sorted(all_results.keys())
    dec_means = [np.mean([r.get('decline',0) for r in all_results[s]]) for s in snames]
    dec_stds  = [np.std([r.get('decline',0) for r in all_results[s]], ddof=1)/
                 max(1, np.sqrt(len(all_results[s]))) for s in snames]
    bars = ax2.bar(range(len(snames)), dec_means, yerr=dec_stds,
                   color=[colors.get(s,'#333') for s in snames], capsize=8, width=0.5)
    ax2.set_xticks(range(len(snames))); ax2.set_xticklabels(snames, fontsize=12)
    ax2.set_ylabel('Early-Late Delta_t Decline', fontsize=13)
    ax2.set_title('Delta_t Decline by Decoding Strategy', fontsize=14)
    ax2.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, dec_means):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                 f'{val:.4f}', ha='center', fontsize=10)
    plt.tight_layout(pad=2.0)
    fig2_path = OUT_DIR / "decoding_strategy_decline.pdf"
    fig2.savefig(fig2_path, dpi=150, bbox_inches='tight')
    plt.close(fig2); print(f"  Decline chart:  {fig2_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--strategies", type=str, default="greedy,beam,nucleus")
    parser.add_argument("--skip_generation", action="store_true")
    args = parser.parse_args()

    all_strategies = [s.strip() for s in args.strategies.split(',')]

    if args.skip_generation:
        # Load all from disk
        all_results = {}
        for sname in all_strategies:
            p = OUT_DIR / f"decoding_{sname}.json"
            if p.exists():
                with open(p) as f:
                    all_results[sname] = json.load(f)
                print(f"  Loaded: {p} ({len(all_results[sname])})")
        if not all_results:
            print("No data found.")
            return
    else:
        # Load beam from diagnostic, identify what needs generation
        all_results = {}
        strategies_to_run = []

        if "beam" in all_strategies:
            beam_data = load_beam_from_diagnostic()
            if beam_data is not None:
                all_results["beam"] = beam_data
                # Save a local copy for future skip runs
                bpath = OUT_DIR / "decoding_beam.json"
                with open(bpath, 'w') as f:
                    json.dump(beam_data, f, indent=2)
                print(f"  Saved local copy: {bpath}")
            else:
                strategies_to_run.append("beam")

        for sname in all_strategies:
            if sname not in all_results:
                strategies_to_run.append(sname)

        if strategies_to_run:
            print(f"\n  Strategies to generate: {strategies_to_run}")
            print(f"  Num samples: {args.num_samples}")
            print("  Loading LLaVA-1.5-7B ...")
            model, processor = load_llava()
            new_data = generate_new_strategies(model, processor, args.num_samples, strategies_to_run)
            all_results.update(new_data)
            del model, processor
            torch.cuda.empty_cache()
        else:
            print("  All strategies already available -- skipping generation.")

    analyze_results(all_results)
    print(f"\nDone. Results in: {OUT_DIR}/")

if __name__ == "__main__":
    main()
