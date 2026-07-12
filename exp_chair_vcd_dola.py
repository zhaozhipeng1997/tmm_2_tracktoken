#!/usr/bin/env python3
"""
Temporal Grounding Decay: VCD and DoLa CHAIR Comparison
=========================================

Design:
  - Uses the same 500 COCO images as the chair_intervention experiment
  - Generates captions using VCD / DoLa decoding on LLaVA-1.5-7B
  - Computes CHAIRs / CHAIRi / Recall on these 500 images

VCD (Visual Contrastive Decoding, CVPR 2024):
  Contrasts clean-image logits with noisy-image logits during decoding:
    logit_vcd = (1+α)·logit_clean - α·logit_noisy

DoLa (Decoding by Contrasting Layers, ICLR 2024):
  Contrasts mature-layer logits with premature-layer logits during decoding:
    logit_dola = logit_mature - logit_premature

Usage:
  python exp_chair_vcd_dola.py --num_samples 20     # quick test
  python exp_chair_vcd_dola.py --num_samples 500    # Full run
"""

import torch, sys, json, os, argparse, random, math
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from transformers import LogitsProcessorList
from transformers.generation.logits_process import LogitsProcessor

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from config import LLAVA_15_7B_HF, COCO_VAL2014, COCO_ANNOTATIONS_ROOT

OUT_DIR = REPO_ROOT / "results" / "chair_vcd_dola"
INTERVENTION_DIR = REPO_ROOT / "results" / "chair_intervention"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_PROMPT = "Please describe this image in detail."
MAX_NEW_TOKENS = 256
SEED = 42

# ═══════════════════════════════════════════════════════════════════════════════
#  VCD LogitsProcessor -- actual generation-time VCD
# ═══════════════════════════════════════════════════════════════════════════════

class VCDLogitsProcessor(LogitsProcessor):
    """VCD: subtract noisy-image logits from clean-image logits at each step."""

    def __init__(self, model, processor, clean_pixel_values, noisy_pixel_values,
                 clean_input_ids, noisy_input_ids, alpha=1.0, cd_beta=0.1):
        self.model = model
        self.processor = processor
        self.clean_pv = clean_pixel_values
        self.noisy_pv = noisy_pixel_values
        self.clean_ids = clean_input_ids
        self.noisy_ids = noisy_input_ids
        self.alpha = alpha
        self.cd_beta = cd_beta

    def __call__(self, input_ids, scores):
        cur_len = input_ids.shape[-1]
        try:
            # Forward noisy path to current length
            noisy_kwargs = {
                "input_ids": self.noisy_ids[:, :cur_len],
                "attention_mask": torch.ones(1, cur_len, device=input_ids.device,
                                              dtype=torch.long),
                "pixel_values": self.noisy_pv,
                "use_cache": False,
            }
            noisy_out = self.model(**noisy_kwargs)
            noisy_logits = noisy_out.logits[:, -1, :]
        except Exception:
            return scores

        clean_lp = F.log_softmax(scores, dim=-1)
        noisy_lp = F.log_softmax(noisy_logits.to(scores.device), dim=-1)
        vcd_lp = (1 + self.alpha) * clean_lp - self.alpha * noisy_lp
        mask = noisy_lp < torch.log(torch.tensor(self.cd_beta, device=scores.device))
        return torch.where(mask, vcd_lp, clean_lp)

# ═══════════════════════════════════════════════════════════════════════════════
#  DoLa LogitsProcessor -- actual generation-time DoLa (static variant)
# ═══════════════════════════════════════════════════════════════════════════════

class DoLaLogitsProcessor(LogitsProcessor):
    """
    DoLa-static: mature layer (31) minus premature layer (16) at each step.
    LLaVA-1.5 has 32 layers (0-indexed 0-31). Mature = 31.
    """

    def __init__(self, model, processor, pixel_values, mature_layer=31, premature_layer=16):
        self.model = model
        self.pixel_values = pixel_values
        self.mature_layer = mature_layer
        self.premature_layer = premature_layer

    def __call__(self, input_ids, scores):
        cur_len = input_ids.shape[-1]
        try:
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=torch.ones(1, cur_len, device=input_ids.device,
                                              dtype=torch.long),
                    pixel_values=self.pixel_values,
                    output_hidden_states=True,
                    use_cache=False,
                )

                all_hidden = outputs.hidden_states
                lm_head = self.model.language_model.lm_head
                lm_dtype = lm_head.weight.dtype

                mature_h = all_hidden[self.mature_layer + 1].clone().to(dtype=lm_dtype)
                prem_h = all_hidden[self.premature_layer + 1].clone().to(dtype=lm_dtype)

                mature_logits = lm_head(mature_h[:, -1:, :]).float().squeeze(1)
                prem_logits = lm_head(prem_h[:, -1:, :]).float().squeeze(1)

            dola_logits = mature_logits - prem_logits
            return dola_logits
        except Exception:
            return scores

# ═══════════════════════════════════════════════════════════════════════════════

def load_llava():
    from PIL import Image as _PILImage
    from transformers import (
        LlavaForConditionalGeneration,
        AutoProcessor, AutoTokenizer, BatchEncoding,
    )
    print(f"  Loading LLaVA-1.5-7B from {LLAVA_15_7B_HF}...")
    model = LlavaForConditionalGeneration.from_pretrained(
        LLAVA_15_7B_HF, torch_dtype=torch.float16,
        attn_implementation="sdpa", device_map="auto"
    ).eval()

    # On older tokenizers builds the fast tokenizer can fail with
    # "data did not match any variant of untagged enum ModelWrapper".
    # We try three strategies in order: (1) default AutoProcessor,
    # (2) use_fast=False, (3) bare CLIPImageProcessor + tokenizer.
    processor = None
    for strategy in ("default", "slow", "manual"):
        try:
            if strategy == "default":
                processor = AutoProcessor.from_pretrained(LLAVA_15_7B_HF)
            elif strategy == "slow":
                tok = AutoTokenizer.from_pretrained(LLAVA_15_7B_HF, use_fast=False)
                processor = AutoProcessor.from_pretrained(
                    LLAVA_15_7B_HF, tokenizer=tok, use_fast=False)
            else:  # manual
                from transformers import CLIPImageProcessor
                tok = AutoTokenizer.from_pretrained(
                    LLAVA_15_7B_HF, use_fast=False)
                tok.pad_token = tok.eos_token
                img_proc = CLIPImageProcessor.from_pretrained(LLAVA_15_7B_HF)

                class _Wrapper:
                    tokenizer = tok
                    def __init__(self): pass
                    def __call__(self, text=None, images=None,
                                   return_tensors="pt", **kw):
                        out = {}
                        if text is not None:
                            t = self.tokenizer(text, return_tensors=return_tensors, **kw)
                            out["input_ids"] = t["input_ids"]
                            out["attention_mask"] = t["attention_mask"]
                        if images is not None:
                            imgs = images if isinstance(images, list) else [images]
                            t = img_proc(images=imgs, return_tensors=return_tensors)
                            out["pixel_values"] = t["pixel_values"]
                        return BatchEncoding(out)
                    def decode(self, *a, **kw):
                        return self.tokenizer.decode(*a, **kw)
                    def batch_decode(self, *a, **kw):
                        return self.tokenizer.batch_decode(*a, **kw)

                processor = _Wrapper()
            # Quick smoke test
            _ = processor(text="test", images=_PILImage.new("RGB", (224, 224)),
                          return_tensors="pt")
            break
        except Exception as e:
            if strategy == "manual":
                raise
            print(f"  Processor strategy '{strategy}' failed: {e}")

    return model, processor

def add_gaussian_noise(pil_img, noise_level=500):
    """Add Gaussian noise (VCD-style distortion)."""
    img_array = np.array(pil_img).astype(np.float32)
    noise = np.random.randn(*img_array.shape) * noise_level
    noisy = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)

def generate_vcd(model, processor, img, prompt_text, max_new=MAX_NEW_TOKENS,
                 alpha=1.0, cd_beta=0.1, noise_step=500):
    """Generate caption with VCD decoding."""

    noisy_img = add_gaussian_noise(img, noise_step)

    fact_text = f"USER: <image>\n{prompt_text}\nASSISTANT:"
    fact_inputs = processor(text=fact_text, images=img, return_tensors="pt").to(model.device)
    noisy_inputs = processor(text=fact_text, images=noisy_img, return_tensors="pt").to(model.device)

    lp = LogitsProcessorList([VCDLogitsProcessor(
        model, processor,
        clean_pixel_values=fact_inputs.pixel_values,
        noisy_pixel_values=noisy_inputs.pixel_values,
        clean_input_ids=fact_inputs.input_ids,
        noisy_input_ids=noisy_inputs.input_ids,
        alpha=alpha, cd_beta=cd_beta,
    )])

    gen_kwargs = dict(
        max_new_tokens=max_new, do_sample=False,
        return_dict_in_generate=True, output_scores=False,
        pad_token_id=processor.tokenizer.eos_token_id,
        logits_processor=lp,
    )

    with torch.inference_mode():
        gen_out = model.generate(**fact_inputs, **gen_kwargs)

    gen_ids = gen_out.sequences[0]
    prompt_len = fact_inputs.input_ids.shape[1]
    caption = processor.decode(gen_ids[prompt_len:], skip_special_tokens=True).strip()
    return caption

def generate_dola(model, processor, img, prompt_text, max_new=MAX_NEW_TOKENS,
                  mature_layer=31, premature_layer=16):
    """Generate caption with DoLa-static decoding."""

    fact_text = f"USER: <image>\n{prompt_text}\nASSISTANT:"
    fact_inputs = processor(text=fact_text, images=img, return_tensors="pt").to(model.device)

    lp = LogitsProcessorList([DoLaLogitsProcessor(
        model, processor,
        pixel_values=fact_inputs.pixel_values,
        mature_layer=mature_layer,
        premature_layer=premature_layer,
    )])

    gen_kwargs = dict(
        max_new_tokens=max_new, do_sample=False,
        return_dict_in_generate=True, output_scores=False,
        pad_token_id=processor.tokenizer.eos_token_id,
        logits_processor=lp,
    )

    with torch.inference_mode():
        gen_out = model.generate(**fact_inputs, **gen_kwargs)

    gen_ids = gen_out.sequences[0]
    prompt_len = fact_inputs.input_ids.shape[1]
    caption = processor.decode(gen_ids[prompt_len:], skip_special_tokens=True).strip()
    return caption

# ═══════════════════════════════════════════════════════════════════════════════

def load_intervention_images():
    """Load the same 500 COCO images used in the intervention experiment."""
    baseline_path = INTERVENTION_DIR / "chair_baseline.json"
    if not baseline_path.exists():
        print(f"  ⚠ chair_baseline.json not found at {baseline_path}")
        print("  Falling back: selecting 500 COCO images with seed=42")
        coco_dir = Path(COCO_VAL2014)
        all_imgs = sorted(coco_dir.glob("*.jpg"))
        random.seed(42)
        selected = sorted(random.sample(all_imgs, 500))
        images = []
        for img_path in selected:
            bn = img_path.stem
            try:
                iid = int(bn.split('_')[-1])
            except ValueError:
                iid = 0
            images.append((bn, Image.open(img_path).convert('RGB'), iid))
        return images

    with open(baseline_path) as f:
        baseline_data = json.load(f)

    images = []
    for rec in baseline_data:
        bn = rec['image_basename']
        iid = rec['image_id']
        img_path = Path(COCO_VAL2014) / f"{bn}.jpg"
        if not img_path.exists():
            # Try alternate patterns
            candidates = sorted(Path(COCO_VAL2014).glob(f"{bn}*.jpg"))
            if not candidates:
                print(f"  [SKIP] Image not found: {bn}")
                continue
            img_path = candidates[0]
        images.append((bn, Image.open(img_path).convert('RGB'), iid))
    return images

def run_generation(model, processor, images, method, num_samples):
    """Generate captions for all images with given method."""
    gen_fn = {'vcd': generate_vcd, 'dola': generate_dola}[method]
    results = []

    selected = images[:num_samples]
    for bn, img, iid in tqdm(selected, desc=f"  {method}"):
        try:
            caption = gen_fn(model, processor, img, BASE_PROMPT)
            results.append({
                'image_id': iid,
                'image_basename': bn,
                'caption': caption,
                'method': method,
            })
        except Exception as e:
            print(f"  [WARN] {bn}/{method}: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'image_id': iid,
                'image_basename': bn,
                'caption': '',
                'method': method,
                'error': str(e),
            })

    out_path = OUT_DIR / f"chair_{method}.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {out_path} (n={len(results)})")
    return results

def run_chair_evaluation():
    """Compute CHAIR for all generated captions."""
    import importlib.util as iu
    spec = iu.spec_from_file_location("ce", str(REPO_ROOT / "common_utils" / "chair_eval.py"))
    m = iu.module_from_spec(spec)
    spec.loader.exec_module(m)
    CHAIR = m.CHAIR

    print(f"\n{'='*60}")
    print(f"  CHAIR Evaluation: VCD & DoLa vs Intervention Methods")
    print(f"{'='*60}")

    evaluator = CHAIR(COCO_ANNOTATIONS_ROOT)
    all_metrics = {}

    # Evaluate VCD, DoLa, and intervention conditions
    conditions = {
        'chair_vcd': OUT_DIR,
        'chair_dola': OUT_DIR,
        'chair_baseline': INTERVENTION_DIR,
        'chair_t_reground': INTERVENTION_DIR,
        'chair_t_continue': INTERVENTION_DIR,
    }

    for label, dir_path in conditions.items():
        if label in ('chair_vcd', 'chair_dola'):
            gp = dir_path / f"{label}.json"
        else:
            gp = dir_path / f"{label}.json"

        if not gp.exists():
            print(f"  [SKIP] {gp.name} -- file not found")
            continue

        with open(gp) as f:
            data = json.load(f)

        inp = OUT_DIR / f"{label}_input.jsonl"
        with open(inp, 'w') as f:
            for r in data:
                if r.get('caption', ''):  # skip empty captions
                    json.dump({'image_id': r['image_id'], 'caption': r['caption']}, f)
                    f.write('\n')

        cd = evaluator.compute_chair(str(inp), 'image_id', 'caption')
        ep = OUT_DIR / f"{label}_eval.json"
        with open(ep, 'w') as f:
            json.dump(cd, f, indent=2)

        om = cd['overall_metrics']
        avg_w = np.mean([len(r['caption'].split()) for r in data
                         if r.get('caption', '')])

        display_name = {
            'chair_vcd': 'VCD',
            'chair_dola': 'DoLa',
            'chair_baseline': 'Baseline',
            'chair_t_reground': 'Reground',
            'chair_t_continue': 'Continue-Only',
        }.get(label, label)

        print(f"  {display_name:<16s} N={len(data):>3d}  "
              f"CHAIRs={om['CHAIRs']*100:5.1f}%  "
              f"CHAIRi={om['CHAIRi']*100:5.1f}%  "
              f"Recall={om['Recall']*100:5.1f}%  "
              f"Words={avg_w:.0f}")

        all_metrics[label] = {
            'display': display_name,
            'n': len(data),
            'CHAIRs': om['CHAIRs'] * 100,
            'CHAIRi': om['CHAIRi'] * 100,
            'Recall': om['Recall'] * 100,
            'Words': avg_w,
        }

    return all_metrics

def generate_latex_table(all_metrics):
    """Generate the expanded comparison table with VCD and DoLa rows."""

    labels_order = ['chair_baseline', 'chair_vcd', 'chair_dola',
                    'chair_t_continue', 'chair_t_reground']

    table_lines = []
    table_lines.append(r"\begin{table}[t]")
    table_lines.append(r"\centering")
    table_lines.append(r"\caption{End-to-end safety monitoring case study with ")
    table_lines.append(r"decoding-time baseline comparisons. ")
    table_lines.append(r"CHAIR evaluation of captions generated under five conditions: ")
    table_lines.append(r"standard greedy (Baseline), VCD (Visual Contrastive Decoding), ")
    table_lines.append(r"DoLa (Decoding by Contrasting Layers), ")
    table_lines.append(r"$\Delta_t$-triggered prefix-conditioned continuation without ")
    table_lines.append(r"(Continue-Only) and with (Reground) explicit re-grounding instruction.}")
    table_lines.append(r"\label{tab:chair_intervention}")
    table_lines.append(r"\small")
    table_lines.append(r"\begin{tabular}{lcccc}")
    table_lines.append(r"\toprule")
    table_lines.append(r"\textbf{Condition} & \textbf{CHAIRs $\downarrow$} & "
                       r"\textbf{CHAIRi $\downarrow$} & \textbf{Recall $\uparrow$} & "
                       r"\textbf{Words} \\")
    table_lines.append(r"\midrule")

    bl_chairs = all_metrics.get('chair_baseline', {}).get('CHAIRs', 0)

    for label in labels_order:
        if label not in all_metrics:
            continue
        m = all_metrics[label]
        delta_str = ""
        if label != 'chair_baseline' and bl_chairs > 0:
            delta_str = r" \small{($\Delta$" + f"={m['CHAIRs'] - bl_chairs:+.1f}" + r"pp)}"
        table_lines.append(
            f"{m['display']} & {m['CHAIRs']:.1f}\\% & {m['CHAIRi']:.1f}\\% & "
            f"{m['Recall']:.1f}\\% & {m['Words']:.0f} \\\\{delta_str}"
        )

    table_lines.append(r"\bottomrule")
    table_lines.append(r"\end{tabular}")
    table_lines.append(r"\end{table}")

    tex_path = OUT_DIR / "chair_extended_table.tex"
    with open(tex_path, 'w') as f:
        f.write('\n'.join(table_lines) + '\n')
    print(f"\n  Extended comparison table saved: {tex_path}")

def print_final_summary(all_metrics):
    """Print a console summary for easy comparison."""

    print(f"\n{'='*70}")
    print(f"  FINAL SUMMARY: CHAIR comparison (same 500 COCO images)")
    print(f"{'='*70}")
    print(f"  {'Condition':<20s} {'CHAIRs':>8s} {'CHAIRi':>8s} "
          f"{'Recall':>8s} {'Words':>7s}")

    bl_chairs = all_metrics.get('chair_baseline', {}).get('CHAIRs', 0)
    for label in ['chair_baseline', 'chair_vcd', 'chair_dola',
                  'chair_t_continue', 'chair_t_reground']:
        if label not in all_metrics:
            continue
        m = all_metrics[label]
        delta_str = ""
        if label != 'chair_baseline' and bl_chairs > 0:
            delta_str = f"  Δ={m['CHAIRs'] - bl_chairs:+.1f}pp"
        print(f"  {m['display']:<20s} {m['CHAIRs']:>7.1f}% {m['CHAIRi']:>7.1f}% "
              f"{m['Recall']:>7.1f}% {m['Words']:>6.0f}{delta_str}")

    # Key comparisons
    if 'chair_vcd' in all_metrics and 'chair_t_reground' in all_metrics:
        vcd_cs = all_metrics['chair_vcd']['CHAIRs']
        rg_cs = all_metrics['chair_t_reground']['CHAIRs']
        print(f"  VCD CHAIRs:           {vcd_cs:.1f}%")
        print(f"  Reground CHAIRs:      {rg_cs:.1f}%")
        print(f"  Difference:           {rg_cs - vcd_cs:+.1f}pp")
    if 'chair_dola' in all_metrics and 'chair_t_reground' in all_metrics:
        dola_cs = all_metrics['chair_dola']['CHAIRs']
        rg_cs = all_metrics['chair_t_reground']['CHAIRs']
        print(f"  DoLa CHAIRs:          {dola_cs:.1f}%")
        print(f"  Reground CHAIRs:      {rg_cs:.1f}%")
        print(f"  Difference:           {rg_cs - dola_cs:+.1f}pp")

# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--methods", type=str, default="vcd,dola",
                       help="Comma-separated: vcd,dola")
    parser.add_argument("--generate_only", action="store_true")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--skip_generation", action="store_true")
    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(',')]

    if args.eval_only:
        all_metrics = run_chair_evaluation()
        generate_latex_table(all_metrics)
        print_final_summary(all_metrics)
        return

    # ── Load images (same as intervention experiment) ──
    print(f"\n{'='*60}")
    print(f"  Loading COCO images (same set as chair_intervention)")
    print(f"{'='*60}")
    images = load_intervention_images()
    print(f"  Loaded {len(images)} images")

    if args.skip_generation:
        print("  Skipping generation -- using existing files")
        all_metrics = run_chair_evaluation()
        generate_latex_table(all_metrics)
        print_final_summary(all_metrics)
        return

    # ── Load model ──
    model, processor = load_llava()

    # ── Generate ──
    for method in methods:
        print(f"\n{'='*60}")
        print(f"  Generating: {method.upper()}")
        print(f"{'='*60}")
        run_generation(model, processor, images, method, args.num_samples)
        torch.cuda.empty_cache()

    del model, processor
    torch.cuda.empty_cache()

    if args.generate_only:
        print("  Generate-only mode -- skipping evaluation.")
        return

    # ── Evaluate ──
    all_metrics = run_chair_evaluation()
    generate_latex_table(all_metrics)
    print_final_summary(all_metrics)
    print("\nDone.")

if __name__ == "__main__":
    main()
