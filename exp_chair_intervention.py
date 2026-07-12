#!/usr/bin/env python3
"""
Temporal Grounding Decay: CHAIR End-to-End Intervention (prefix-conditioned single-turn)
========================================================================================

Design:
  1. Intervention method: single-turn prompt with prefix context
     In single turn prompt the generated in prefix Pass as context:
         USER: <image>\nHere is a partial description: "{prefix}"\n
               {instruction}\nASSISTANT:
  2. reground vs continue-only:
     - reground: "Take another look at the image. Continue with NEW details
                  not yet mentioned. Do not repeat."
     - continue: "Continue the description with new details not yet mentioned."
  3. Threshold: smoothed Δ_t < 0.05, aligned to nearest sentence end
  4. Full caption = prefix + " " + continuation

Conditions:
  - baseline:   full greedy generation
  - t_reground: prefix-conditioned + reground instruction
  - t_continue: prefix-conditioned + continue-only instruction

Usage:
  rm -rf results/chair_intervention/
  python exp_chair_intervention.py --num_samples 20
  python exp_chair_intervention.py --num_samples 500
"""

import torch, sys, json, os, argparse, random
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from config import LLAVA_15_7B_HF, COCO_VAL2014, COCO_ANNOTATIONS_ROOT

OUT_DIR = REPO_ROOT / "results" / "chair_intervention"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_PROMPT = "Please describe this image in detail."
REGROUND_INSTRUCTION = (
    "Take another look at the image. "
    "Continue the description with NEW details not yet mentioned. Do not repeat."
)
CONTINUE_INSTRUCTION = (
    "Continue the description with new details not yet mentioned."
)

SMOOTH_WINDOW = 10
MIN_TOKENS_FOR_INTV = 30
MAX_NEW_TOKENS = 256
DELTA_THRESHOLD = 0.05
CONSECUTIVE_COUNT = 3

def load_llava():
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    m = LlavaForConditionalGeneration.from_pretrained(
        LLAVA_15_7B_HF, torch_dtype=torch.float16,
        attn_implementation="sdpa", device_map="auto"
    ).eval()
    p = AutoProcessor.from_pretrained(LLAVA_15_7B_HF)
    return m, p

def generate_greedy(model, processor, img, prompt_text, max_new=MAX_NEW_TOKENS):
    """Greedy generation. Returns (gen_ids_tensor, prompt_len, pixel_values)."""
    fact_inputs = processor(
        text=f"USER: <image>\n{prompt_text}\nASSISTANT:",
        images=img, return_tensors="pt"
    ).to(model.device)

    gen_kwargs = dict(max_new_tokens=max_new, do_sample=False,
                      return_dict_in_generate=True, output_scores=False,
                      pad_token_id=processor.tokenizer.eos_token_id)
    with torch.inference_mode():
        gen_out = model.generate(**fact_inputs, **gen_kwargs)

    gen_ids = gen_out.sequences[0]
    prompt_len = fact_inputs.input_ids.shape[1]
    return gen_ids, prompt_len, fact_inputs.pixel_values

def compute_delta_with_pv(model, processor, gen_ids, prompt_len, pixel_values):
    """Δ_t = logP(token|I,ctx) - logP(token|no_image,ctx). Eq.1."""
    gen_tokens = gen_ids[prompt_len:]
    num_tokens = len(gen_tokens)
    if num_tokens == 0:
        return []

    f_ids = gen_ids.unsqueeze(0)
    with torch.inference_mode():
        f_out = model(input_ids=f_ids, attention_mask=torch.ones_like(f_ids),
                      pixel_values=pixel_values)
        f_lp = torch.log_softmax(f_out.logits[0].float(), dim=-1)

    cf_text = f"USER: {BASE_PROMPT}\nASSISTANT:"
    cf_inputs = processor(text=cf_text, images=None, return_tensors="pt").to(model.device)
    c_ids = torch.cat([cf_inputs.input_ids, gen_tokens.unsqueeze(0)], dim=1)
    with torch.inference_mode():
        c_out = model(input_ids=c_ids, attention_mask=torch.ones_like(c_ids))
        c_lp = torch.log_softmax(c_out.logits[0].float(), dim=-1)

    f_plen = f_ids.shape[1] - num_tokens
    c_plen = cf_inputs.input_ids.shape[1]

    deltas = []
    for t_idx, tid in enumerate(gen_tokens):
        fp = f_plen - 1 + t_idx
        cp = c_plen - 1 + t_idx
        t = tid.item()
        if 0 <= fp < f_lp.shape[0] and 0 <= cp < c_lp.shape[0]:
            deltas.append(float(f_lp[fp, t].item() - c_lp[cp, t].item()))
        else:
            deltas.append(0.0)
    return deltas

def smooth(values, window):
    if not values: return []
    out = []
    for i in range(len(values)):
        s = max(0, i - window + 1)
        out.append(float(np.mean(values[s:i+1])))
    return out

def find_zero_crossing(smoothed, min_step=MIN_TOKENS_FOR_INTV,
                       threshold=DELTA_THRESHOLD, consecutive=CONSECUTIVE_COUNT):
    """Find first position >= min_step where N consecutive smoothed values all < threshold."""
    for i in range(min_step, len(smoothed) - consecutive + 1):
        if all(smoothed[i+j] < threshold for j in range(consecutive)):
            return i
    return -1

def align_to_sentence_end(gen_tokens, tokenizer, intv_pos):
    """Walk forward from intv_pos to the nearest sentence boundary (period)."""
    pos = intv_pos
    for offset in range(0, 25):
        if pos + offset >= len(gen_tokens):
            break
        tok = gen_tokens[pos + offset].item()
        decoded = tokenizer.decode([tok])
        if '.' in decoded or decoded.strip() in {'.', ';'}:
            return pos + offset + 1  # include the period
    for offset in range(0, min(15, len(gen_tokens) - intv_pos)):
        p = intv_pos + offset
        tok = gen_tokens[p].item()
        decoded = tokenizer.decode([tok])
        if decoded.startswith(' ') or decoded.startswith('\n'):
            return p
    return intv_pos

def generate_prefix_continuation(model, processor, img, prefix_text,
                                  instruction_text, max_new=MAX_NEW_TOKENS):
    """Single-turn prefix-conditioned continuation."""
    prompt = (
        f"USER: <image>\n"
        f"Here is a partial description: \"{prefix_text}\"\n"
        f"{instruction_text}\n"
        f"ASSISTANT:"
    )

    inputs = processor(text=prompt, images=img, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        gen_out = model.generate(
            **inputs,
            max_new_tokens=max_new, do_sample=False,
            return_dict_in_generate=True, output_scores=False,
            pad_token_id=processor.tokenizer.eos_token_id,
        )

    continuation = processor.decode(
        gen_out.sequences[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    ).strip()

    full_caption = f"{prefix_text} {continuation}" if continuation else prefix_text
    return full_caption, continuation

# ════════════════════════════════════════════════════════════

def run_generation(num_samples):
    print(f"Loading LLaVA-1.5-7B ... (threshold={DELTA_THRESHOLD}, prefix-conditioned)")
    model, processor = load_llava()

    coco_dir = Path(COCO_VAL2014)
    all_imgs = sorted(coco_dir.glob("*.jpg"))
    random.seed(42)
    selected = sorted(random.sample(all_imgs, min(num_samples, len(all_imgs))))

    images = {}
    for img_path in selected:
        bn = img_path.stem
        try: iid = int(bn.split('_')[-1])
        except ValueError: iid = 0
        images[bn] = (Image.open(img_path).convert('RGB'), iid)

    # ── Phase 1: Baseline ──
    print(f"\nPhase 1: Baseline captions + Δ_t trajectories (N={len(selected)})")
    baseline_records = []
    for bn, (img, iid) in tqdm(list(images.items()), desc="  baseline"):
        try:
            gen_ids, prompt_len, pixel_values = generate_greedy(
                model, processor, img, BASE_PROMPT
            )
            gen_tokens = gen_ids[prompt_len:]
            deltas = compute_delta_with_pv(model, processor, gen_ids, prompt_len, pixel_values)
            smoothed_vals = smooth(deltas, SMOOTH_WINDOW)
            caption = processor.decode(gen_tokens, skip_special_tokens=True).strip()

            raw_intv = find_zero_crossing(smoothed_vals)
            if raw_intv >= 0 and raw_intv < len(gen_tokens):
                aligned_intv = align_to_sentence_end(gen_tokens, processor.tokenizer, raw_intv)
            else:
                aligned_intv = -1

            prefix_text = ""
            if aligned_intv >= 0 and aligned_intv < len(gen_tokens):
                prefix_text = processor.decode(
                    gen_tokens[:aligned_intv], skip_special_tokens=True
                ).strip()

            baseline_records.append(dict(
                image_id=iid, image_basename=bn,
                caption=caption,
                delta_trajectory=deltas,
                smoothed_delta=smoothed_vals,
                num_tokens=len(deltas),
                raw_zero_crossing=raw_intv,
                aligned_intervention_point=aligned_intv,
                prefix_text=prefix_text,
                prefix_length=len(prefix_text.split()) if prefix_text else 0,
            ))
            del pixel_values, gen_ids; torch.cuda.empty_cache()
        except Exception as e:
            print(f"  [WARN] {bn}: {e}")
            import traceback; traceback.print_exc()

    with open(OUT_DIR / "chair_baseline.json", 'w') as f:
        json.dump(baseline_records, f, indent=2)
    eligible = [r for r in baseline_records if r['aligned_intervention_point'] >= 0]
    print(f"  Saved: {len(baseline_records)} baseline ({len(eligible)} eligible)")

    # ── Phase 2: reground + continue (prefix-conditioned single-turn) ──
    for label, instruction in [("t_reground", REGROUND_INSTRUCTION),
                                ("t_continue", CONTINUE_INSTRUCTION)]:
        desc = "reground" if "another look" in instruction else "continue-only"
        print(f"\nPhase: {label} ({desc})")
        results = []

        for bn, (img, iid) in tqdm(list(images.items()), desc=f"  {label}"):
            try:
                br = next((r for r in baseline_records if r['image_basename'] == bn), None)
                if not br or not br['prefix_text']:
                    continue

                full_caption, continuation = generate_prefix_continuation(
                    model, processor, img, br['prefix_text'], instruction
                )
                results.append(dict(
                    image_id=iid, image_basename=bn,
                    caption=full_caption,
                    prefix_text=br['prefix_text'],
                    continuation_text=continuation,
                    num_tokens=0,
                    delta_trajectory=[],
                    smoothed_delta=[],
                    intervention_point=br['aligned_intervention_point'],
                    intervention_count=1,
                    condition=label,
                ))
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"  [WARN] {bn}: {e}")
                import traceback; traceback.print_exc()

        out_path = OUT_DIR / f"chair_{label}.json"
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  Saved: {out_path} (n={len(results)})")

    del model, processor
    torch.cuda.empty_cache()

# ════════════════════════════════════════════════════════════

def run_chair_evaluation():
    import importlib.util as iu
    spec = iu.spec_from_file_location("ce", str(REPO_ROOT / "common_utils" / "chair_eval.py"))
    m = iu.module_from_spec(spec); spec.loader.exec_module(m)
    CHAIR = m.CHAIR

    print(f"\nCHAIR Evaluation")
    evaluator = CHAIR(COCO_ANNOTATIONS_ROOT)

    conditions = ["chair_baseline.json", "chair_t_reground.json", "chair_t_continue.json"]
    for fname in conditions:
        gp = OUT_DIR / fname
        if not gp.exists():
            print(f"  [SKIP] {fname}")
            continue
        with open(gp) as f: gd = json.load(f)
        label = fname.replace("chair_", "").replace(".json", "")
        inp = OUT_DIR / f"chair_input_{label}.jsonl"
        with open(inp, 'w') as f:
            for r in gd:
                json.dump({'image_id': r['image_id'], 'caption': r['caption']}, f)
                f.write('\n')
        cd = evaluator.compute_chair(str(inp), 'image_id', 'caption')
        ep = OUT_DIR / f"chair_eval_{label}.json"
        with open(ep, 'w') as f: json.dump(cd, f, indent=2)
        om = cd['overall_metrics']
        print(f"  {label:<14s} N={len(gd):>3d}  CHAIRs={om['CHAIRs']*100:5.1f}%  "
              f"CHAIRi={om['CHAIRi']*100:5.1f}%  Recall={om['Recall']*100:5.1f}%  "
              f"Len={om['Len']:.1f}")

def analyze_and_plot():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix'})

    labels = ['baseline', 't_reground', 't_continue']
    colors = {'baseline': '#4472C4', 't_reground': '#ED7D31', 't_continue': '#A5A5A5'}
    display = {'baseline': 'Baseline', 't_reground': 'Reground', 't_continue': 'Continue-Only'}

    gen, chair = {}, {}
    for lab in labels:
        p = OUT_DIR / f"chair_{lab}.json"
        if p.exists():
            with open(p) as f: gen[lab] = json.load(f)
        p = OUT_DIR / f"chair_eval_{lab}.json"
        if p.exists():
            with open(p) as f: chair[lab] = json.load(f)

    # ── Trajectory plot ──
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bl = gen.get('baseline', [])
    bins = {i: [] for i in range(120)}
    for r in bl:
        sm = r.get('smoothed_delta', [])
        for i, v in enumerate(sm[:120]): bins[i].append(v)
    ss = sorted(i for i in bins if len(bins[i]) >= 3)
    ax.plot(ss, [np.mean(bins[i]) for i in ss], color=colors['baseline'], lw=2, label='Baseline')
    ax.axhline(y=0, color='gray', ls='--', lw=1, alpha=0.5)
    ax.axhline(y=DELTA_THRESHOLD, color='red', ls=':', lw=1, alpha=0.4,
               label=f'Intervention threshold ({DELTA_THRESHOLD})')

    ips = [r.get('intervention_point', -1) for r in gen.get('t_reground', [])
           if r.get('intervention_point', -1) > 0]
    if ips:
        mip = np.mean(ips)
        ax.axvline(x=mip, color='orange', ls='--', lw=1.5, alpha=0.6,
                   label=f'Mean intervention (step {mip:.0f})')

    ax.set_xlabel('Generation Step', fontsize=13)
    ax.set_ylabel(r'Smoothed $\Delta_t$', fontsize=13)
    ax.set_title(r'Smoothed $\Delta_t$ Trajectory (Baseline, text-only counterfactual)', fontsize=14)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.2)
    plt.tight_layout(pad=2.0)
    fig.savefig(OUT_DIR / "chair_trajectory_comparison.pdf", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ── CHAIR bar chart ──
    if len(chair) >= 2:
        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
        lp = [lab for lab in labels if lab in chair]
        cs = [chair[lab]['overall_metrics']['CHAIRs'] * 100 for lab in lp]
        ci = [chair[lab]['overall_metrics']['CHAIRi'] * 100 for lab in lp]
        for ax_i, vals, title in [(ax1, cs, 'Sentence-Level Hallucination (CHAIRs)'),
                                   (ax2, ci, 'Word-Level Hallucination (CHAIRi)')]:
            bars = ax_i.bar(range(len(lp)), vals, color=[colors[lab] for lab in lp], width=0.5)
            ax_i.set_xticks(range(len(lp)))
            ax_i.set_xticklabels([display[lab] for lab in lp], fontsize=10)
            ax_i.set_ylabel('%', fontsize=12); ax_i.set_title(title, fontsize=13)
            ax_i.grid(True, alpha=0.3, axis='y')
            for bar, v in zip(bars, vals):
                ax_i.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                          f'{v:.1f}', ha='center', fontsize=9)
        plt.suptitle(r'CHAIR: Baseline vs Reground vs Continue-Only', fontsize=14, y=1.01)
        plt.tight_layout(pad=2.0)
        fig2.savefig(OUT_DIR / "chair_comparison_chart.pdf", dpi=150, bbox_inches='tight')
        plt.close(fig2)

    # ── LaTeX table ──
    table_lines = []
    table_lines.append(r"\begin{table}[t]")
    table_lines.append(r"\centering")
    table_lines.append(r"\caption{End-to-end safety monitoring case study: ")
    table_lines.append(r"CHAIR evaluation of captions generated with and without ")
    table_lines.append(r"$\Delta_t$-triggered re-grounding.}")
    table_lines.append(r"\label{tab:chair_intervention}")
    table_lines.append(r"\small")
    table_lines.append(r"\begin{tabular}{lcccc}")
    table_lines.append(r"\toprule")
    table_lines.append(r"\textbf{Condition} & \textbf{CHAIRs $\downarrow$} & "
                       r"\textbf{CHAIRi $\downarrow$} & \textbf{Recall $\uparrow$} & "
                       r"\textbf{Words} \\")
    table_lines.append(r"\midrule")

    for lab in labels:
        if lab not in chair: continue
        m = chair[lab]['overall_metrics']
        gg = gen.get(lab, [])
        avg_w = np.mean([len(r['caption'].split()) for r in gg]) if gg else 0
        table_lines.append(
            f"{display[lab]} & {m['CHAIRs']*100:.1f}\\% & {m['CHAIRi']*100:.1f}\\% & "
            f"{m['Recall']*100:.1f}\\% & {avg_w:.0f} \\\\"
        )

    table_lines.append(r"\bottomrule")
    table_lines.append(r"\end{tabular}")
    table_lines.append(r"\end{table}")

    tex_path = OUT_DIR / "chair_comparison_table.tex"
    with open(tex_path, 'w') as f:
        f.write('\n'.join(table_lines) + '\n')
    print(f"\n  LaTeX table saved: {tex_path}")

    # ── Console summary ──
    print(f"\n{'='*70}")
    print(f"  BASELINE Δ_t TRAJECTORY (threshold={DELTA_THRESHOLD})")
    print(f"  N={len(bl)}, avg len={np.mean([r['num_tokens'] for r in bl]):.0f} tokens")

    decline_vals = []
    for r in bl:
        sm = r.get('smoothed_delta', [])
        T = len(sm)
        if T >= 20:
            decline_vals.append(np.mean(sm[:T//2]) - np.mean(sm[T//2:]))
    if decline_vals:
        print(f"  decline (early-late): {np.mean(decline_vals):+.4f} "
              f"(positive={sum(1 for d in decline_vals if d>0)}/{len(decline_vals)})")

    print(f"\n  INTERVENTION POINT")
    for lab in ['t_reground', 't_continue']:
        rr = gen.get(lab, [])
        ips_list = [r.get('intervention_point', -1) for r in rr if r.get('intervention_point', -1) > 0]
        if ips_list:
            pw = [len(r.get('prefix_text', '').split()) for r in rr if r.get('prefix_text')]
            print(f"  {display.get(lab, lab):<16} pos={np.mean(ips_list):.0f}±{np.std(ips_list):.0f}"
                  f" [{min(ips_list)},{max(ips_list)}], prefix={np.mean(pw):.0f}w")

    print(f"\n  CHAIR RESULTS")
    print(f"  {'Condition':<16} {'CHAIRs':>8} {'CHAIRi':>8} {'Recall':>8} {'Len':>6} {'Words':>7}")
    bl_cs = chair.get('baseline', {}).get('overall_metrics', {}).get('CHAIRs', 0) * 100
    for lab in labels:
        if lab not in chair: continue
        m = chair[lab]['overall_metrics']
        cs = m['CHAIRs'] * 100; ci = m['CHAIRi'] * 100; rec = m['Recall'] * 100
        delta_str = f" Δ={cs - bl_cs:+.1f}%" if (lab != 'baseline' and bl_cs > 0) else ""
        gg = gen.get(lab, [])
        avg_w = np.mean([len(rf['caption'].split()) for rf in gg]) if gg else 0
        print(f"  {display.get(lab, lab):<16} {cs:>7.1f}% {ci:>7.1f}% {rec:>7.1f}% "
              f"{m['Len']:>5.1f} {avg_w:>6.0f}{delta_str}")

    # ── Sample comparison ──
    print(f"\n  SAMPLE CAPTIONS")
    bl_by = {r['image_basename']: r for r in gen.get('baseline', [])}
    rg_by = {r['image_basename']: r for r in gen.get('t_reground', [])}
    ct_by = {r['image_basename']: r for r in gen.get('t_continue', [])}
    common = sorted(set(bl_by) & set(rg_by) & set(ct_by))[:3]
    for i, bn in enumerate(common):
        b, r, c = bl_by[bn], rg_by[bn], ct_by[bn]
        print(f"  [{i}] {bn}")
        print(f"      baseline   ({len(b['caption'].split())}w): {b['caption'][:200]}")
        print(f"      reground   ({len(r['caption'].split())}w): {r['caption'][:200]}")
        print(f"      continue   ({len(c['caption'].split())}w): {c['caption'][:200]}")
        pf = r.get('prefix_text', '')
        cr = r.get('continuation_text', '')
        print(f"      [prefix {len(pf.split())}w]: {pf[:120]}")
        print(f"      [cont   {len(cr.split())}w]: {cr[:120]}")
        print()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--generate_only", action="store_true")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--analyze_only", action="store_true")
    parser.add_argument("--skip_generation", action="store_true")
    args = parser.parse_args()

    if args.analyze_only:
        analyze_and_plot(); return
    if args.eval_only:
        run_chair_evaluation(); return
    if not args.skip_generation:
        run_generation(args.num_samples)
    if args.generate_only:
        print("Done."); return
    run_chair_evaluation()
    analyze_and_plot()
    print("Done.")

if __name__ == "__main__":
    main()