#!/usr/bin/env python3
"""
Temporal Grounding Decay: Multi-Model Causal Re-Grounding
========================================================
REUSE: results/intervention/intervention_{A,C,placebo,none}.json (N=500, LLaVA)
       where A="Based on what you see..." = C4, C="Stay focused..." = C3
NEW:   only runs InternVL3.5 re-grounding experiment
ANALYZE: merge LLaVA (reuse) + InternVL (new) → cross-model comparison

Usage:
  python exp_multi_model_regrounding.py --model internvl --num_samples 200
         → loads existing LLaVA data, runs InternVL, then merges
  python exp_multi_model_regrounding.py --analyze_only
         → analyze all existing data only

Output: results/multi_model_regrounding/
"""

import torch, sys, json, os, argparse, random
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from config import LLAVA_15_7B_HF, INTERNVL35_8B, COCO_VAL2014

OUT_DIR = REPO_ROOT / "results" / "multi_model_regrounding"
OUT_DIR.mkdir(parents=True, exist_ok=True)
INTERVENTION_DIR = REPO_ROOT / "results" / "intervention"

# ── Existing data mapping: intervention filename → condition name ──
# intervention_A = "Based on what you see in the image, continue describing." → "based" (=C4)
# intervention_C = "Stay focused on the image. Continue describing the scene." → "stay" (=C3)
# intervention_placebo → "placebo"
# intervention_none → "none"
CONDITION_MAP = {
    "A": "based",    # C4
    "C": "stay",     # C3
    "placebo": "placebo",
    "none": "none",
}

PROMPTS = {
    "stay":    "Stay focused on the image. Continue describing the scene.",
    "based":   "Based on what you see in the image, continue describing.",
    "placebo": "Continue describing the scene.",
    "none":    None,
}

INTERVENTION_POSITION = 50

# ═══════════════════════════════════════════════════════════════════════════════
#  LLaVA: reuse existing intervention data
# ═══════════════════════════════════════════════════════════════════════════════

def convert_intervention_record(r, cond_name):
    """Convert intervention_A.json format to reground experiment standard format.

    intervention_*.json already has:
      caption, delta_trajectory, num_tokens, intervention_step, condition, image_id
    Need to add: intervention_position (fixed to intervention_step)
    Note: intervention_step is dynamically triggered (running mean < 0), not fixed position.
    But pre/post analysis is unaffected (pre=5 steps before, post=10 steps after).
    For cross-condition comparison, only delta_trajectory and intervention_step are needed.
    """
    d = r.get('delta_trajectory', [])
    i_step = r.get('intervention_step', -1)
    return {
        'caption': r.get('caption', ''),
        'delta_trajectory': d,
        'num_tokens': len(d),
        'intervention_position': i_step,
        'condition': cond_name,
        'image_id': r.get('image_id', ''),
    }

def load_llava_from_intervention():
    """Load LLaVA re-grounding results from existing intervention data."""
    llava_results = {}
    for fname, cond_name in CONDITION_MAP.items():
        fpath = INTERVENTION_DIR / f"intervention_{fname}.json"
        if not fpath.exists():
            print(f"  ⚠ {fpath} not found, skipping {cond_name}")
            continue
        with open(fpath) as f:
            raw = json.load(f)
        converted = [convert_intervention_record(r, cond_name) for r in raw]

        # Save to multi_model_regrounding directory
        out_path = OUT_DIR / f"reground_llava_{cond_name}.json"
        with open(out_path, 'w') as f:
            json.dump(converted, f, indent=2)

        llava_results[cond_name] = converted
        n_intv = sum(1 for r in converted if r['intervention_position'] > 0)
        print(f"  ✅ intervention_{fname}.json → reground_llava_{cond_name}.json "
              f"(N={len(converted)}, intervened={n_intv})")
    return llava_results

# ═══════════════════════════════════════════════════════════════════════════════
#  InternVL3.5: fixed-position intervention insertion + post-hoc F/shuffled-C dual forward
# ═══════════════════════════════════════════════════════════════════════════════

def load_internvl():
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(
        INTERNVL35_8B, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map="auto",
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(INTERNVL35_8B, trust_remote_code=True)
    return model, tokenizer

def generate_internvl_one(model, tokenizer, img_path, condition, max_new=256):
    """InternVL3.5: two-step chat + sequential post-hoc Δ_t (memory-efficient).

     Sequential F then C: forward F, extract logits, free GPU, forward C,
      extract logits -- never hold two full forward results simultaneously.
      Saves ~2GiB per sample.

     After chat(), free pixel_values cache between calls.
    """
    from internvl3_5.utils.causal_generator_optimized_internvl import (
        load_image, shuffle_pil_patches,
    )

    img_pil = Image.open(img_path).convert('RGB')
    inter_prompt = PROMPTS.get(condition)
    base_prompt = "Please describe this image in detail."

    pv_factual = load_image(img_pil).to(dtype=model.dtype, device=model.device)
    gen_config = dict(max_new_tokens=max_new // 2, do_sample=False, temperature=1.0)

    q1 = '<image>\n' + base_prompt
    r1 = model.chat(tokenizer, pv_factual, q1, gen_config)
    response1 = r1[0] if isinstance(r1, (tuple, list)) else r1
    torch.cuda.empty_cache()

    if inter_prompt is None:
        full_response = response1
        intervention_applied = False
    else:
        continuation = f"{base_prompt}\n\n{response1}\n\n{inter_prompt}\n\nPlease continue."
        q2 = '<image>\n' + continuation
        r2 = model.chat(tokenizer, pv_factual, q2, gen_config)
        response2 = r2[0] if isinstance(r2, (tuple, list)) else r2
        full_response = response1 + " " + inter_prompt + " " + response2
        intervention_applied = True
        torch.cuda.empty_cache()

    # Post-hoc Δ_t: sequential F then C
    try:
        num_image_token = getattr(model, 'num_image_token', 256)
        num_tiles = pv_factual.shape[0]
        IMG_CONTEXT = '<IMG_CONTEXT>'
        IMG_START, IMG_END = '<img>', '</img>'
        model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT)

        image_tokens_str = IMG_START + IMG_CONTEXT * (num_image_token * num_tiles) + IMG_END
        query = image_tokens_str + "\n" + base_prompt
        factual_tokens = tokenizer(query, return_tensors="pt").to(model.device)
        resp_ids = tokenizer(full_response, return_tensors="pt").input_ids.to(model.device)

        full_f_ids = torch.cat([factual_tokens.input_ids, resp_ids], dim=1)
        full_f_mask = torch.ones_like(full_f_ids)
        image_flags = torch.ones(num_tiles, 1, dtype=torch.long, device=model.device)
        pv_f = pv_factual.unsqueeze(0) if pv_factual.dim() == 3 else pv_factual

        base_len = factual_tokens.input_ids.shape[1]
        num_gen = full_f_ids.shape[1] - base_len
        delta = [0.0] * num_gen
        f_lp_full = None

        with torch.inference_mode():
            # Step 1: factual forward → extract log-probs → free
            f_out = model(input_ids=full_f_ids, attention_mask=full_f_mask,
                         pixel_values=pv_f, image_flags=image_flags)
            f_lp_full = torch.log_softmax(f_out.logits[0, base_len-1:base_len-1+num_gen, :].float(), dim=-1).cpu()
            del f_out
            torch.cuda.empty_cache()

            # Step 2: counterfactual → shuffle image → forward → extract log-probs
            shuffled_pil = shuffle_pil_patches(img_pil)
            pv_shuffled = load_image(shuffled_pil).to(dtype=model.dtype, device=model.device)
            pv_s = pv_shuffled.unsqueeze(0) if pv_shuffled.dim() == 3 else pv_shuffled

            c_out = model(input_ids=full_f_ids, attention_mask=full_f_mask,
                         pixel_values=pv_s, image_flags=image_flags)
            c_lp_full = torch.log_softmax(c_out.logits[0, base_len-1:base_len-1+num_gen, :].float(), dim=-1).cpu()
            del c_out, pv_shuffled, pv_s
            torch.cuda.empty_cache()

        # Compute Δ_t on CPU
        gen_ids = full_f_ids[0, base_len:].cpu()
        for t_idx in range(min(num_gen, len(gen_ids))):
            tid = gen_ids[t_idx].item()
            f_lp = f_lp_full[t_idx, tid].item()
            c_lp = c_lp_full[t_idx, tid].item()
            delta[t_idx] = float(f_lp - c_lp)

        del f_lp_full, c_lp_full, full_f_ids, full_f_mask
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"  [WARN] InternVL Δ_t failed for {Path(img_path).stem}: {e}")
        delta = [0.0] * len(full_response.split())

    del pv_factual
    torch.cuda.empty_cache()

    r1_tokens = len(tokenizer(response1, return_tensors="pt").input_ids[0])
    return {
        'caption': full_response,
        'delta_trajectory': delta,
        'num_tokens': len(delta),
        'intervention_position': r1_tokens if intervention_applied else -1,
        'condition': condition,
        'image_id': Path(img_path).stem,
    }

def run_internvl(num_samples):
    coco_dir = Path(COCO_VAL2014)
    all_imgs = sorted(coco_dir.glob("*.jpg"))
    random.seed(42)
    selected = random.sample(all_imgs, min(num_samples, len(all_imgs)))

    conditions = list(PROMPTS.keys())
    all_results = {c: [] for c in conditions}

    print("  Loading InternVL3.5-8B ...")
    model, tokenizer = load_internvl()

    for img_path in tqdm(selected, desc="  internvl"):
        for cond in conditions:
            try:
                r = generate_internvl_one(model, tokenizer, str(img_path), cond)
                all_results[cond].append(r)
            except Exception as e:
                print(f"  [WARN] {img_path.stem}/{cond}: {e}")

    for cond in conditions:
        out_path = OUT_DIR / f"reground_internvl_{cond}.json"
        with open(out_path, 'w') as f:
            json.dump(all_results[cond], f, indent=2)
        n_intv = sum(1 for r in all_results[cond] if r['intervention_position'] > 0)
        print(f"  Saved: {out_path} ({len(all_results[cond])}, intervened={n_intv})")

    del model, tokenizer
    torch.cuda.empty_cache()
    return all_results

# ═══════════════════════════════════════════════════════════════════════════════
#  Analysis (merged LLaVA + InternVL)
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_all():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['mathtext.fontset'] = 'stix'

    models = ["llava", "internvl"]
    model_labels = {"llava": "LLaVA-1.5-7B", "internvl": "InternVL3.5-8B"}
    conditions = list(PROMPTS.keys())
    model_data = {}

    for m in models:
        model_data[m] = {}
        for cond in conditions:
            p = OUT_DIR / f"reground_{m}_{cond}.json"
            if p.exists():
                with open(p) as f:
                    model_data[m][cond] = json.load(f)

    print(f"\n{'='*80}")
    print(f"  Multi-Model Causal Re-Grounding Analysis")
    print(f"{'='*80}")

    for m in models:
        if not model_data.get(m):
            continue
        print(f"\n  {'─'*70}")
        print(f"  Model: {m}")
        print(f"  {'─'*70}")
        print(f"  {'Condition':<12s} {'N':>5s} {'Pre Δ̄':>10s} "
              f"{'Post Δ̄':>10s} {'ΔΔ':>10s}")

        for cond in sorted(conditions):
            results = model_data[m].get(cond, [])
            pre_vals, post_vals = [], []
            for r in results:
                delta = r.get('delta_trajectory', [])
                intv_pos = r.get('intervention_position', -1)
                if intv_pos > 0 and len(delta) > intv_pos + 5:
                    pre = np.mean(delta[max(0, intv_pos - 5):intv_pos])
                    post_start = intv_pos + 5
                    post_end = min(intv_pos + 25, len(delta))
                    if post_start < post_end:
                        post = np.mean(delta[post_start:post_end])
                        pre_vals.append(pre)
                        post_vals.append(post)
            if pre_vals:
                print(f"  {cond:<12s} {len(pre_vals):>5d} {np.mean(pre_vals):>+10.4f} "
                      f"{np.mean(post_vals):>+10.4f} {np.mean(post_vals)-np.mean(pre_vals):>+10.4f}")

    # ── Cross-model comparison chart ──
    av = {m: {} for m in models if m in model_data}
    for m in av:
        for cond in conditions:
            results = model_data[m].get(cond, [])
            diffs = []
            for r in results:
                delta = r.get('delta_trajectory', [])
                intv_pos = r.get('intervention_position', -1)
                if intv_pos > 0 and len(delta) > intv_pos + 5:
                    pre = np.mean(delta[max(0, intv_pos - 5):intv_pos])
                    post_start = intv_pos + 5
                    post_end = min(intv_pos + 25, len(delta))
                    if post_start < post_end:
                        post = np.mean(delta[post_start:post_end])
                        diffs.append(post - pre)
            if diffs:
                av[m][cond] = {
                    'mean': np.mean(diffs),
                    'sem': np.std(diffs, ddof=1) / np.sqrt(len(diffs)),
                    'n': len(diffs),
                }

    if len(av) >= 1:
        fig, axes = plt.subplots(1, len(av), figsize=(7 * len(av), 5), squeeze=False)
        colors = {'stay': '#4472C4', 'based': '#ED7D31', 'placebo': '#A5A5A5', 'none': '#70AD47'}

        for mi, m in enumerate(sorted(av.keys())):
            ax = axes[0][mi]
            x_labels, means, stds, bar_colors = [], [], [], []
            for cond in sorted(av[m].keys()):
                if cond not in av[m]:
                    continue
                x_labels.append(cond)
                means.append(av[m][cond]['mean'])
                stds.append(av[m][cond]['sem'])
                bar_colors.append(colors.get(cond, '#333'))
            bars = ax.bar(range(len(x_labels)), means, yerr=stds, color=bar_colors, capsize=6, width=0.5)
            ax.set_xticks(range(len(x_labels)))
            ax.set_xticklabels(x_labels, fontsize=10)
            ax.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
            ax.set_ylabel('ΔΔ (Post - Pre)', fontsize=12)
            ax.set_title(f'{model_labels.get(m, m)} (N={av[m].get("stay",{}).get("n","?")})', fontsize=13)
            ax.grid(True, alpha=0.2, axis='y')
            for bar, val in zip(bars, means):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                        f'{val:+.4f}', ha='center', fontsize=9)

        plt.tight_layout(pad=2.0)
        fig_path = OUT_DIR / "multi_model_regrounding_comparison.pdf"
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"\n  Cross-model chart: {fig_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="internvl",
                       choices=["internvl", "all"])
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--analyze_only", action="store_true")
    args = parser.parse_args()

    # Always load LLaVA from intervention data
    print("Loading LLaVA re-grounding data from intervention results...")
    load_llava_from_intervention()

    if args.analyze_only:
        analyze_all()
        return

    # Generate InternVL if requested
    if args.model in ("internvl", "all"):
        print(f"\n{'='*60}")
        print(f"  InternVL3.5 Re-Grounding (N={args.num_samples})")
        print(f"{'='*60}")
        run_internvl(args.num_samples)

    analyze_all()
    print(f"\nDone. Results in: {OUT_DIR}/")

if __name__ == "__main__":
    main()
