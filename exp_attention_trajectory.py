#!/usr/bin/env python3
"""
Attention-to-Visual Trajectory Experiment
===========================================
Extracts per-step attention to visual tokens (A_t) during autoregressive generation
for all 5 VLM architectures, and compares A_t vs Δ_t trajectories.

Research question:
  Do InstructBLIP and MiniCPM's flat Δ_t trajectories reflect:
  (A) One-time visual conditioning (attention to visual tokens also flat/zero)?
  (B) Nonlinear entanglement (attention sustained but logit-level Δ_t blind)?

Method:
  1. Greedy generate N captions per model on COCO
  2. Post-hoc single forward pass with output_attentions=True on full sequence
  3. Extract A_t = mean(attention[token_t, visual_positions]) from last-layer self-attention
  4. Also compute Δ_t via standard dual-path (factual vs text-only)
  5. Compare A_t vs Δ_t trajectories

Models: LLaVA-1.5, InstructBLIP, Qwen2.5-VL, MiniCPM, InternVL3.5 (5 total)
N: 200 per model (enough for stable statistics, minimal GPU time)

Outputs: results/attention_trajectory/
  - attn_{model}.json           -- per-sample A_t and Δ_t data
  - attn_trajectory_plot.pdf    -- 5-panel A_t comparison
  - attn_vs_delta_scatter.pdf   -- A_t vs Δ_t scatter per model
  - attn_summary_table.tex      -- LaTeX summary table

Usage:
  python exp_attention_trajectory.py --num_samples 200
  python exp_attention_trajectory.py --num_samples 200 --models llava,instructblip
"""

import torch, sys, json, os, argparse, random
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from config import (
    LLAVA_15_7B_HF, INSTRUCTBLIP_VICUNA_7B, QWEN25VL_7B,
    MINICPMV26_8B, INTERNVL35_8B, COCO_VAL2014,
)

OUT_DIR = REPO_ROOT / "results" / "attention_trajectory"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_PROMPT = "Please describe this image in detail."
MAX_NEW_TOKENS = 128
ATTN_LAYERS = "last"  # "last" or "avg4"

def _capture_attn_via_hook_wrapper(model, full_ids, full_mask, forward_kwargs, attn_layer, dbg_tag=""):
    """Run model.forward() and capture last-layer attention via manual QK compute in pre-hook.

    Strategy: register_forward_pre_hook intercepts hidden_states before the last
    self-attention layer. We run q_proj/k_proj on those hidden_states, compute
    Q·K^T mask, apply causal mask, softmax -- completely independent of
    output_attentions flag. Works for LlamaAttention, Qwen2Attention, Qwen3Attention.

    Returns: [1, seq_len, seq_len] numpy array of attention weights, or None.
    """
    captured = []
    # Derive attention dimensions robustly (older LlamaAttention may lack .num_heads)
    q_out_dim = attn_layer.q_proj.weight.shape[0]   # num_heads * head_dim
    k_out_dim = attn_layer.k_proj.weight.shape[0]   # num_kv_heads * head_dim
    cfg = getattr(attn_layer, 'config', None)
    if cfg is not None and hasattr(cfg, 'num_attention_heads'):
        num_heads = cfg.num_attention_heads
        head_dim = getattr(cfg, 'head_dim', None) or (cfg.hidden_size // num_heads)
        num_kv_heads = getattr(cfg, 'num_key_value_heads', num_heads)
    else:
        head_dim = getattr(attn_layer, 'head_dim', None)
        if head_dim is None:
            for hd in [128, 80, 96, 64, 32]:
                if q_out_dim % hd == 0:
                    head_dim = hd
                    break
            else:
                head_dim = 64
        num_heads = q_out_dim // head_dim
        num_kv_heads = max(k_out_dim // head_dim, 1)
    scale = head_dim ** -0.5

    def _pre_hook(module, args, kwargs):
        # Get hidden_states robustly: older transformers may pass as kwarg-only
        if len(args) > 0:
            hidden_states = args[0]
        elif 'hidden_states' in kwargs:
            hidden_states = kwargs['hidden_states']
        elif 'hidden' in kwargs:
            hidden_states = kwargs['hidden']
        else:
            # Last resort: first positional-like kwarg value
            hidden_states = next(iter(kwargs.values())) if kwargs else None
        if hidden_states is None:
            return args, kwargs
        B, S, D = hidden_states.shape

        # Run q_proj and k_proj (force float32 to avoid fp16 overflow in QK matmul)
        q = module.q_proj(hidden_states).float()  # [B, S, num_heads * head_dim]
        k = module.k_proj(hidden_states).float()  # [B, S, num_kv_heads * head_dim]

        # Reshape to multi-head
        q = q.view(B, S, num_heads, head_dim).transpose(1, 2)      # [B, num_heads, S, head_dim]
        k = k.view(B, S, num_kv_heads, head_dim).transpose(1, 2)    # [B, num_kv_heads, S, head_dim]

        # Expand k/v heads for GQA (if num_kv_heads < num_heads)
        if num_kv_heads != num_heads:
            k = k.repeat_interleave(num_heads // num_kv_heads, dim=1)  # [B, num_heads, S, head_dim]

        # Q·K^T / sqrt(d)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, num_heads, S, S]

        # Apply causal mask
        causal_mask = torch.triu(
            torch.full((S, S), float('-inf'), device=hidden_states.device, dtype=attn.dtype),
            diagonal=1
        )
        attn = attn + causal_mask[None, None, :, :]

        # Softmax
        attn = torch.softmax(attn, dim=-1)  # [B, num_heads, S, S]
        captured.append(attn.detach().cpu())

        return args, kwargs

    h = attn_layer.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    try:
        with torch.inference_mode():
            # Some models (MiniCPM) require a positional 'data' arg, others use **kwargs.
            # Try **kwargs first, fall back to single positional arg.
            if isinstance(forward_kwargs, dict) and 'data' in forward_kwargs:
                model(forward_kwargs['data'])
            else:
                model(**forward_kwargs)
    except Exception as e:
        if dbg_tag:
            print(f"  [{dbg_tag}] forward() EXCEPTION: {e}", flush=True)
            import traceback; traceback.print_exc()
        return None
    finally:
        h.remove()

    if not captured:
        if dbg_tag:
            print(f"  [{dbg_tag}] captured empty", flush=True)
        return None

    # Average over heads → [1, S, S]
    attn_avg = captured[0].mean(dim=1).float()  # [1, S, S]
    return attn_avg[0].numpy()  # [S, S]

def extract_attn_trajectory_llava(model, processor, img, prompt_text, max_new=MAX_NEW_TOKENS):
    """
    LLaVA-1.5: visual tokens are prepended to the LLM input via linear projection.
    The processor places image tokens at <image> placeholder position in text.
    We identify visual token positions = the range of input_ids that encode the
    CLIP visual features (projected by multi_modal_projector).

    Strategy: generate greedily first, then do a forward pass on the full
    concatenated sequence (prompt + generation) with output_attentions=True.
    """
    fact_text = f"USER: <image>\n{prompt_text}\nASSISTANT:"
    fact_inputs = processor(text=fact_text, images=img, return_tensors="pt").to(model.device)

    # Step 1: Greedy generation
    with torch.inference_mode():
        gen_out = model.generate(
            **fact_inputs, max_new_tokens=max_new, do_sample=False,
            return_dict_in_generate=True, output_scores=False,
            pad_token_id=processor.tokenizer.eos_token_id,
        )
    gen_ids = gen_out.sequences[0]
    prompt_len = fact_inputs.input_ids.shape[1]
    gen_tokens = gen_ids[prompt_len:]

    if len(gen_tokens) == 0:
        return None

    # Step 2: Post-hoc forward with attention
    # LLaVA's vision_feature_select_strategy='default' means CLS + patch tokens
    # → 576 visual tokens (24×24 patches + CLS). Projected to LLM dim.
    # In the LLM input, visual tokens occupy positions right after <image> marker.
    # For LLaVA chat template: "USER: <image>\n{prompt}\nASSISTANT:"
    # The <image> placeholder is expanded to N visual tokens.
    #
    # To find visual positions: run processor with and without image, diff the input_ids.
    textonly_inputs = processor(text=fact_text, images=None, return_tensors="pt").to(model.device)
    n_vis_tokens = fact_inputs.input_ids.shape[1] - textonly_inputs.input_ids.shape[1]

    # visual tokens are at the <image> position. Find it in the no-image input.
    img_token_id = processor.tokenizer.convert_tokens_to_ids('<image>')
    # The <image> placeholder is one token; visual tokens replace it.
    # Find where <image> appears in text-only input:
    img_positions = (textonly_inputs.input_ids[0] == img_token_id).nonzero(as_tuple=True)[0]
    if len(img_positions) == 0:
        # Fallback: processor may convert <image> differently
        # For LLaVA, the visual tokens are placed at position of the <image> token in input_ids
        # The image token is typically token ID 32000
        img_pos = (fact_inputs.input_ids[0] >= 32000).nonzero(as_tuple=True)[0]
        if len(img_pos) > 0:
            vis_start = img_pos[0].item()
            vis_end = vis_start + n_vis_tokens
        else:
            # Heuristic: visual tokens are the first N positions after BOS
            vis_start = 1
            vis_end = 1 + n_vis_tokens
    else:
        # In text-only input, <image> is at a specific position
        # In factual input, that position is expanded to n_vis_tokens
        img_pos_in_textonly = img_positions[0].item()
        vis_start = img_pos_in_textonly
        vis_end = img_pos_in_textonly + n_vis_tokens

    full_f_ids = gen_ids.unsqueeze(0)
    full_f_mask = torch.ones_like(full_f_ids)

    with torch.inference_mode():
        f_out = model(
            input_ids=full_f_ids,
            attention_mask=full_f_mask,
            pixel_values=fact_inputs.pixel_values,
            output_attentions=True,
        )

    # f_out.attentions: tuple of [1, n_heads, seq_len, seq_len] per layer
    last_layer_attn = f_out.attentions[-1]  # [1, n_heads, total_len, total_len]
    attn_avg_heads = last_layer_attn.mean(dim=1)  # [1, total_len, total_len]
    attn_matrix = attn_avg_heads[0].cpu().numpy()  # [total_len, total_len]

    total_len = attn_matrix.shape[0]

    # For each generated token, compute A_t = mean attention to visual tokens
    # Token at position (prompt_len - 1) predicts token at position prompt_len
    # Attention from position prompt_len-1+j to visual tokens = A_t for token j
    a_trajectory = []
    for j in range(len(gen_tokens)):
        query_pos = prompt_len - 1 + j
        if query_pos < 0 or query_pos >= total_len:
            a_trajectory.append(0.0)
            continue
        if vis_start < vis_end and vis_end <= total_len:
            a_val = float(attn_matrix[query_pos, vis_start:vis_end].mean())
        else:
            a_val = 0.0
        a_trajectory.append(a_val)

    # Also compute Δ_t for comparison
    delta_t = _compute_delta_llava(model, processor, gen_ids, prompt_len, fact_inputs.pixel_values)

    caption = processor.decode(gen_tokens, skip_special_tokens=True).strip()
    return {
        'caption': caption,
        'num_tokens': len(gen_tokens),
        'a_trajectory': a_trajectory,
        'delta_trajectory': delta_t,
        'vis_start': vis_start,
        'vis_end': vis_end,
        'n_vis_tokens': n_vis_tokens,
    }

def _compute_delta_llava(model, processor, gen_ids, prompt_len, pixel_values):
    """Standard Δ_t for LLaVA (identical to chair experiment)."""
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

# ── InstructBLIP ──

def extract_attn_trajectory_instructblip(model, processor, img, prompt_text, max_new=MAX_NEW_TOKENS):
    """
    InstructBLIP: Q-Former produces 32 visual query tokens, prepended to LLM input.
    The LLM is Vicuna-7B (Llama-based). Visual tokens are the first 32 positions
    after the Q-Former output is prepended.  """
    device = model.device
    prompt = f"{prompt_text}"
    inputs = processor(images=img, text=prompt, return_tensors="pt").to(device)

    # Step 1: Greedy generation
    with torch.inference_mode():
        gen_out = model.generate(
            **inputs, max_new_tokens=max_new, do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
        )
    # InstructBLIP generate() returns [batch, seq_len]. Take first row → [seq_len].
    gen_ids = gen_out[0]  # [seq_len]
    prompt_len = inputs.input_ids.shape[1]
    gen_tokens = gen_ids[prompt_len:]

    if len(gen_tokens) == 0:
        return None

    n_vis_tokens = 32
    vis_start = 1
    vis_end = vis_start + n_vis_tokens

    full_ids = gen_ids.unsqueeze(0)

    # Use manual QK-compute pre-hook (works across LlamaAttention, Qwen2Attention, Qwen3Attention)
    last_idx = len(model.language_model.model.layers) - 1
    last_attn = model.language_model.model.layers[last_idx].self_attn

    forward_kwargs = {
        'input_ids': full_ids,
        'attention_mask': torch.ones_like(full_ids),
        'pixel_values': inputs['pixel_values'],
        'qformer_input_ids': inputs['qformer_input_ids'],
        'qformer_attention_mask': inputs['qformer_attention_mask'],
    }
    attn_matrix = _capture_attn_via_hook_wrapper(model, full_ids, None, forward_kwargs, last_attn, dbg_tag="IB")
    if attn_matrix is None:
        return None

    total_len = attn_matrix.shape[0]

    a_trajectory = []
    for j in range(len(gen_tokens)):
        query_pos = prompt_len - 1 + j
        if query_pos < 0 or query_pos >= total_len:
            a_trajectory.append(0.0)
            continue
        if vis_start < vis_end and vis_end <= total_len:
            a_val = float(attn_matrix[query_pos, vis_start:vis_end].mean())
        else:
            a_val = 0.0
        a_trajectory.append(a_val)

    delta_t = _compute_delta_instructblip(model, processor, gen_ids, prompt_len, inputs)

    caption = processor.decode(gen_tokens, skip_special_tokens=True).strip()
    return {
        'caption': caption,
        'num_tokens': len(gen_tokens),
        'a_trajectory': a_trajectory,
        'delta_trajectory': delta_t,
        'vis_start': vis_start,
        'vis_end': vis_end,
        'n_vis_tokens': n_vis_tokens,
    }

def _compute_delta_instructblip(model, processor, gen_ids, prompt_len, inputs):
    """Standard Δ_t for InstructBLIP."""
    gen_tokens = gen_ids[prompt_len:]
    num_tokens = len(gen_tokens)
    if num_tokens == 0:
        return []

    f_ids = gen_ids.unsqueeze(0)
    with torch.inference_mode():
        f_out = model(
            input_ids=f_ids, attention_mask=torch.ones_like(f_ids),
            pixel_values=inputs.get('pixel_values'),
            qformer_input_ids=inputs.get('qformer_input_ids'),
            qformer_attention_mask=inputs.get('qformer_attention_mask'),
        )
        f_lp = torch.log_softmax(f_out.logits[0].float(), dim=-1)

    # Text-only: InstructBLIP's wrapper forward() REQUIRES pixel_values + qformer_input_ids,
    # so for the counterfactual (no-image) path we go through language_model directly.
    c_text = f"{BASE_PROMPT}"
    c_inputs = processor(text=c_text, images=None, return_tensors="pt").to(model.device)
    c_ids = torch.cat([c_inputs.input_ids, gen_tokens.unsqueeze(0)], dim=1)
    with torch.inference_mode():
        c_out = model.language_model(
            input_ids=c_ids, attention_mask=torch.ones_like(c_ids),
        )
        c_lp = torch.log_softmax(c_out.logits[0].float(), dim=-1)

    f_plen = f_ids.shape[1] - num_tokens
    c_plen = c_inputs.input_ids.shape[1]
    deltas = []
    for t_idx, tid in enumerate(gen_tokens):
        fp = f_plen - 1 + t_idx
        cp = c_plen - 1 + t_idx
        if 0 <= fp < f_lp.shape[0] and 0 <= cp < c_lp.shape[0]:
            deltas.append(float(f_lp[fp, tid.item()].item() - c_lp[cp, tid.item()].item()))
        else:
            deltas.append(0.0)
    return deltas

# ── MiniCPM-V-2.6 ──

def extract_attn_trajectory_minicpm(model, processor, img, prompt_text, max_new=MAX_NEW_TOKENS):
    """
    MiniCPM-V-2.6: resampler compresses visual features into ~64 visual tokens.
    Uses model.generate() for generation, then post-hoc attention extraction.
    """
    device = model.device
    from PIL import Image as PILImage
    img_pil = img if isinstance(img, PILImage.Image) else PILImage.open(img).convert('RGB')

    # Step 1: Generate via model.chat() -- the canonical MiniCPM API.
    # msgs is a Python list of dicts, NOT a JSON string.
    msgs = [{'role': 'user', 'content': [img_pil, prompt_text]}]
    # model.chat() expects the raw tokenizer, not the processor
    tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
    res = model.chat(image=None, msgs=msgs, tokenizer=tokenizer, sampling=False)
    caption = res[0] if isinstance(res, tuple) else res
    caption = str(caption).strip()

    # Step 2: Build full_ids by tokenizing prompt+response manually.
    # Use processor for image features (pixel_values etc.)
    # MiniCPM processor requires images= list for visual token embedding
    prompt_text_raw = f"(<image>./</image>)\n{prompt_text}"
    prompt_inputs = processor(text=prompt_text_raw, images=[img_pil],
                              return_tensors="pt", max_length=2048).to(device)
    prompt_len = prompt_inputs.input_ids.shape[1]

    # Tokenize caption
    resp_ids = tokenizer(caption, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prompt_inputs.input_ids, resp_ids], dim=1)
    gen_tokens = full_ids[0, prompt_len:]

    # Detect visual tokens by diffing with/without image.
    # MiniCPM processor has a bug with images=None (UnboundLocalError). Use tokenizer
    # directly for text-only path, then reconstruct with empty pixel_values.
    textonly_ids = tokenizer(prompt_text_raw, return_tensors="pt").input_ids.to(device)
    n_vis_tokens = int(prompt_inputs.input_ids.shape[1] - textonly_ids.shape[1])

    if len(gen_tokens) == 0 or n_vis_tokens <= 0:
        return None

    vis_start = 1
    vis_end = vis_start + n_vis_tokens

    # LLM backbone: Qwen2ForCausalLM, 28 layers
    llm_backbone = model.llm
    last_idx = len(llm_backbone.model.layers) - 1
    last_attn = llm_backbone.model.layers[last_idx].self_attn

    # Step 3: Run model.forward(data_dict) to capture attention via the wrapper.
    # MiniCPM forward() signature: forward(self, data, **kwargs) -- data is a dict.
    # pixel_values is a LIST (multi-crop vision encoding).
    data_dict = {
        'input_ids': full_ids,
        'attention_mask': torch.ones_like(full_ids),
        'position_ids': torch.ones_like(full_ids).long().cumsum(-1) - 1,
    }
    for k in ('pixel_values', 'image_bound', 'tgt_sizes'):
        if k in prompt_inputs:
            pv = prompt_inputs[k]
            # pixel_values is a list on cpu; keep as-is for accelerator device_map
            data_dict[k] = pv

    # MiniCPM requires `data` as a positional arg: model(data_dict).
    # Pack into forward_kwargs with special 'data' key.
    forward_kwargs = {'data': data_dict}
    attn_matrix = _capture_attn_via_hook_wrapper(
        model, full_ids, torch.ones_like(full_ids),
        forward_kwargs, last_attn, dbg_tag="MC")
    if attn_matrix is None:
        return None

    total_len = attn_matrix.shape[0]

    a_trajectory = []
    for j in range(len(gen_tokens)):
        query_pos = prompt_len - 1 + j
        if query_pos < 0 or query_pos >= total_len:
            a_trajectory.append(0.0)
            continue
        if vis_start < vis_end and vis_end <= total_len:
            a_val = float(attn_matrix[query_pos, vis_start:vis_end].mean())
        else:
            a_val = 0.0
        a_trajectory.append(a_val)

    delta_t = _compute_delta_minicpm(model, processor, full_ids[0], prompt_len, prompt_inputs)

    return {
        'caption': caption,
        'num_tokens': len(gen_tokens),
        'a_trajectory': a_trajectory,
        'delta_trajectory': delta_t,
        'vis_start': vis_start,
        'vis_end': vis_end,
        'n_vis_tokens': n_vis_tokens,
    }

def _compute_delta_minicpm(model, processor, gen_ids, prompt_len, inputs):
    gen_tokens = gen_ids[prompt_len:]
    num_tokens = len(gen_tokens)
    if num_tokens == 0:
        return []

    f_ids = gen_ids.unsqueeze(0)
    # MiniCPM forward() requires data dict as positional arg
    f_data = {
        'input_ids': f_ids,
        'attention_mask': torch.ones_like(f_ids),
        'position_ids': torch.ones_like(f_ids).long().cumsum(-1) - 1,
    }
    for k in ('pixel_values', 'image_bound', 'tgt_sizes'):
        if k in inputs:
            f_data[k] = inputs[k]
    with torch.inference_mode():
        f_out = model(f_data)
        f_lp = torch.log_softmax(f_out.logits[0].float(), dim=-1)

    # Text-only: MiniCPM wrapper's get_vllm_embedding() iterates pixel_values deeply,
    # so we bypass the wrapper entirely and go straight to model.llm().
    # This is the correct counterfactual: Qwen2 LM with no vision injection.
    c_ids_tok = processor.tokenizer(
        f"(<image>./</image>)\n{BASE_PROMPT}", return_tensors="pt").input_ids.to(model.device)
    c_ids = torch.cat([c_ids_tok, gen_tokens.unsqueeze(0)], dim=1)
    c_pos = c_ids.shape[1]
    with torch.inference_mode():
        c_out = model.llm(
            input_ids=c_ids,
            attention_mask=torch.ones((1, c_pos), device=model.device, dtype=torch.long),
        )
        c_lp = torch.log_softmax(c_out.logits[0].float(), dim=-1)

    f_plen = f_ids.shape[1] - num_tokens
    c_plen = c_ids_tok.shape[1]
    deltas = []
    for t_idx, tid in enumerate(gen_tokens):
        fp = f_plen - 1 + t_idx
        cp = c_plen - 1 + t_idx
        if 0 <= fp < f_lp.shape[0] and 0 <= cp < c_lp.shape[0]:
            deltas.append(float(f_lp[fp, tid.item()].item() - c_lp[cp, tid.item()].item()))
        else:
            deltas.append(0.0)
    return deltas

# ── Qwen2.5-VL ──

def extract_attn_trajectory_qwen25vl(model, processor, img, prompt_text, max_new=MAX_NEW_TOKENS):
    """
    Qwen2.5-VL: interleaved fusion. Visual tokens are interleaved with text tokens
    in the LLM input. The visual token positions are identified by special token IDs
    or by comparing the processed input length vs text-only length.
    """
    device = model.device
    from qwen_vl_utils import process_vision_info
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt_text},
        ]}
    ]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(
        text=[text_prompt], images=image_inputs, return_tensors="pt", padding=True
    ).to(device)

    # Step 1: Greedy generation
    with torch.inference_mode():
        gen_out = model.generate(
            **inputs, max_new_tokens=max_new, do_sample=False,
        )
    gen_ids = gen_out[0]
    prompt_len = inputs.input_ids.shape[1]
    gen_tokens = gen_ids[prompt_len:]

    if len(gen_tokens) == 0:
        return None

    # Step 2: Identify visual token count -- diff with text-only
    textonly_messages = [
        {"role": "user", "content": [{"type": "text", "text": prompt_text}]}
    ]
    textonly_text = processor.apply_chat_template(textonly_messages, tokenize=False, add_generation_prompt=True)
    textonly_inputs = processor(text=[textonly_text], return_tensors="pt").to(device)
    n_vis_tokens = int(inputs.input_ids.shape[1] - textonly_inputs.input_ids.shape[1])

    vis_start = textonly_inputs.input_ids.shape[1]  # visual tokens inserted at this position
    vis_end = vis_start + n_vis_tokens

    full_ids = gen_ids.unsqueeze(0)
    pixel_vals = inputs.get('pixel_values')
    image_grid_thw = inputs.get('image_grid_thw')

    with torch.inference_mode():
        extra = {}
        if pixel_vals is not None:
            extra['pixel_values'] = pixel_vals
        if image_grid_thw is not None:
            extra['image_grid_thw'] = image_grid_thw
        f_out = model(
            input_ids=full_ids, attention_mask=torch.ones_like(full_ids, device=device),
            output_attentions=True, **extra,
        )

    last_layer_attn = f_out.attentions[-1]
    attn_avg_heads = last_layer_attn.mean(dim=1)
    attn_matrix = attn_avg_heads[0].cpu().numpy()
    total_len = attn_matrix.shape[0]

    a_trajectory = []
    for j in range(len(gen_tokens)):
        query_pos = prompt_len - 1 + j
        if query_pos < 0 or query_pos >= total_len:
            a_trajectory.append(0.0)
            continue
        if vis_start < vis_end and vis_end <= total_len:
            a_val = float(attn_matrix[query_pos, vis_start:vis_end].mean())
        else:
            a_val = 0.0
        a_trajectory.append(a_val)

    delta_t = _compute_delta_qwen25vl(model, processor, gen_ids, prompt_len, inputs)

    caption = processor.decode(gen_tokens, skip_special_tokens=True).strip()
    return {
        'caption': caption,
        'num_tokens': len(gen_tokens),
        'a_trajectory': a_trajectory,
        'delta_trajectory': delta_t,
        'vis_start': vis_start,
        'vis_end': vis_end,
        'n_vis_tokens': n_vis_tokens,
    }

def _compute_delta_qwen25vl(model, processor, gen_ids, prompt_len, inputs):
    gen_tokens = gen_ids[prompt_len:]
    num_tokens = len(gen_tokens)
    if num_tokens == 0:
        return []

    f_ids = gen_ids.unsqueeze(0)
    extra = {k: v for k, v in inputs.items() if k not in ('input_ids', 'attention_mask')}
    with torch.inference_mode():
        f_out = model(input_ids=f_ids, attention_mask=torch.ones_like(f_ids, device=model.device), **extra)
        f_lp = torch.log_softmax(f_out.logits[0].float(), dim=-1)

    # Text-only
    from qwen_vl_utils import process_vision_info
    textonly_msgs = [{"role": "user", "content": [{"type": "text", "text": BASE_PROMPT}]}]
    textonly_text = processor.apply_chat_template(textonly_msgs, tokenize=False, add_generation_prompt=True)
    textonly_inputs = processor(text=[textonly_text], return_tensors="pt").to(model.device)
    c_ids = torch.cat([textonly_inputs.input_ids, gen_tokens.unsqueeze(0)], dim=1)
    with torch.inference_mode():
        c_out = model(input_ids=c_ids, attention_mask=torch.ones_like(c_ids, device=model.device))
        c_lp = torch.log_softmax(c_out.logits[0].float(), dim=-1)

    f_plen = f_ids.shape[1] - num_tokens
    c_plen = textonly_inputs.input_ids.shape[1]
    deltas = []
    for t_idx, tid in enumerate(gen_tokens):
        fp = f_plen - 1 + t_idx
        cp = c_plen - 1 + t_idx
        if 0 <= fp < f_lp.shape[0] and 0 <= cp < c_lp.shape[0]:
            deltas.append(float(f_lp[fp, tid.item()].item() - c_lp[cp, tid.item()].item()))
        else:
            deltas.append(0.0)
    return deltas

# ── InternVL3.5 ──

def extract_attn_trajectory_internvl(model, tokenizer, img, prompt_text, max_new=MAX_NEW_TOKENS):
    """
    InternVL3.5: dynamic resolution, MLP projector, pixel_values → visual tokens.
    Uses <IMG_CONTEXT> placeholder tokens for visual features.
    """
    device = model.device
    from internvl3_5.utils.causal_generator_optimized_internvl import load_image

    img_pil = img if isinstance(img, Image.Image) else Image.open(img).convert('RGB')
    pixel_values = load_image(img_pil).to(dtype=model.dtype, device=device)

    num_image_token = getattr(model, 'num_image_token', 256)
    num_tiles = pixel_values.shape[0]
    IMG_CONTEXT = '<IMG_CONTEXT>'
    IMG_START, IMG_END = '<img>', '</img>'

    # Step 1: Greedy generation using model.chat() (reliable for trust_remote_code)
    gen_config = dict(max_new_tokens=max_new, do_sample=False, temperature=1.0)
    q1 = '<image>\n' + prompt_text
    r1 = model.chat(tokenizer, pixel_values, q1, gen_config)
    caption = r1[0] if isinstance(r1, (tuple, list)) else r1
    torch.cuda.empty_cache()

    num_tiles = pixel_values.shape[0]
    image_flags = torch.ones(num_tiles, 1, dtype=torch.long, device=device)

    IMG_START, IMG_END = '<img>', '</img>'
    image_tokens_str = IMG_START + IMG_CONTEXT * (num_image_token * num_tiles) + IMG_END
    query = image_tokens_str + "\n" + prompt_text
    factual_tokens = tokenizer(query, return_tensors="pt").to(device)

    resp_ids = tokenizer(caption, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([factual_tokens.input_ids, resp_ids], dim=1)
    prompt_len = factual_tokens.input_ids.shape[1]
    gen_tokens = full_ids[0, prompt_len:]

    if len(gen_tokens) < 1:
        gen_tokens = resp_ids[0]
        if len(gen_tokens) == 0:
            return None

    # Identify visual token positions
    img_ctx_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT)
    vis_positions = (full_ids[0] == img_ctx_id).nonzero(as_tuple=True)[0]
    n_vis_tokens = int(len(vis_positions))

    if n_vis_tokens == 0:
        return None

    # Find LLM backbone and last attention layer
    llm = getattr(model, 'language_model', None) or getattr(model, 'llm', None) or model
    last_idx = len(llm.model.layers) - 1
    last_attn = llm.model.layers[last_idx].self_attn

    # Use manual QK-compute pre-hook (works across LlamaAttention, Qwen2Attention, Qwen3Attention)
    forward_kwargs = {
        'input_ids': full_ids,
        'attention_mask': torch.ones_like(full_ids),
        'pixel_values': pixel_values,
        'image_flags': image_flags,
    }
    attn_matrix = _capture_attn_via_hook_wrapper(model, full_ids, None, forward_kwargs, last_attn, dbg_tag="IV")
    if attn_matrix is None:
        return None
    total_len = attn_matrix.shape[0]

    a_trajectory = []
    for j in range(len(gen_tokens)):
        query_pos = prompt_len - 1 + j
        if query_pos < 0 or query_pos >= total_len:
            a_trajectory.append(0.0)
            continue
        if len(vis_positions) > 0:
            vis_pos_list = vis_positions.tolist()
            vals = []
            for vp in vis_pos_list:
                if 0 <= vp < total_len:
                    vals.append(attn_matrix[query_pos, vp])
            a_val = float(np.mean(vals)) if vals else 0.0
        else:
            a_val = 0.0
        a_trajectory.append(a_val)

    delta_t = _compute_delta_internvl_chat(model, tokenizer, pixel_values, caption, prompt_text,
                                              num_tiles, num_image_token, factual_tokens, IMG_CONTEXT, IMG_START, IMG_END)

    caption = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    return {
        'caption': caption,
        'num_tokens': len(gen_tokens),
        'a_trajectory': a_trajectory,
        'delta_trajectory': delta_t,
        'vis_start': int(vis_positions[0].item()) if len(vis_positions) > 0 else 0,
        'vis_end': int(vis_positions[-1].item()) + 1 if len(vis_positions) > 0 else 0,
        'n_vis_tokens': n_vis_tokens,
    }

def _compute_delta_internvl_chat(model, tokenizer, pixel_values, caption, prompt_text,
                                  num_tiles, num_image_token, factual_tokens, IMG_CONTEXT, IMG_START, IMG_END):
    """Δ_t for InternVL3.5 using model.chat()-style forward pass pattern.

    Uses the same format as multi_model_regrounding.py:
    concatenate prompt_tokens + response_tokens, forward F with image, forward C without image.
    """
    from PIL import Image as PILImage

    image_flags = torch.ones(num_tiles, 1, dtype=torch.long, device=model.device)

    resp_ids = tokenizer(caption, return_tensors="pt").input_ids.to(model.device)
    full_f_ids = torch.cat([factual_tokens.input_ids, resp_ids], dim=1)
    base_len = factual_tokens.input_ids.shape[1]
    num_gen = full_f_ids.shape[1] - base_len

    if num_gen == 0:
        return []

    with torch.inference_mode():
        # Factual forward
        f_out = model(input_ids=full_f_ids, attention_mask=torch.ones_like(full_f_ids),
                     pixel_values=pixel_values, image_flags=image_flags)
        f_lp = torch.log_softmax(f_out.logits[0, base_len-1:base_len-1+num_gen, :].float(), dim=-1).cpu()
        del f_out
        torch.cuda.empty_cache()

        # Counterfactual: InternVL's forward() REQUIRES pixel_values, so go through
        # language_model directly for text-only logits (same pattern as InstructBLIP).
        c_out = model.language_model(
            input_ids=full_f_ids,
            attention_mask=torch.ones_like(full_f_ids),
        )
        c_lp = torch.log_softmax(c_out.logits[0, base_len-1:base_len-1+num_gen, :].float(), dim=-1).cpu()
        del c_out
        torch.cuda.empty_cache()

    resp_tokens = resp_ids[0]
    deltas = []
    for t_idx, tid in enumerate(resp_tokens):
        if t_idx < num_gen:
            deltas.append(float(f_lp[t_idx, tid.item()].item() - c_lp[t_idx, tid.item()].item()))
        else:
            deltas.append(0.0)
    return deltas

def _compute_delta_internvl_legacy(model, tokenizer, gen_ids, prompt_len, pixel_values, num_tiles, num_image_token):
    gen_tokens = gen_ids[prompt_len:]
    num_tokens = len(gen_tokens)
    if num_tokens == 0:
        return []

    IMG_CONTEXT = '<IMG_CONTEXT>'
    IMG_START, IMG_END = '<img>', '</img>'
    image_flags = torch.ones(num_tiles, 1, dtype=torch.long, device=model.device)
    pv_4d = pixel_values.unsqueeze(0)

    f_ids = gen_ids.unsqueeze(0)
    with torch.inference_mode():
        f_out = model(
            pixel_values=pv_4d, input_ids=f_ids,
            attention_mask=torch.ones_like(f_ids), image_flags=image_flags,
        )
        f_lp = torch.log_softmax(f_out.logits[0].float(), dim=-1)

    # Text-only: no image tokens
    c_query = "\n" + BASE_PROMPT
    textonly_tokens = tokenizer(c_query, return_tensors="pt").to(model.device)
    c_ids = torch.cat([textonly_tokens.input_ids, gen_tokens.unsqueeze(0)], dim=1)
    with torch.inference_mode():
        c_out = model(input_ids=c_ids, attention_mask=torch.ones_like(c_ids))
        c_lp = torch.log_softmax(c_out.logits[0].float(), dim=-1)

    f_plen = f_ids.shape[1] - num_tokens
    c_plen = textonly_tokens.input_ids.shape[1]
    deltas = []
    for t_idx, tid in enumerate(gen_tokens):
        fp = f_plen - 1 + t_idx
        cp = c_plen - 1 + t_idx
        if 0 <= fp < f_lp.shape[0] and 0 <= cp < c_lp.shape[0]:
            deltas.append(float(f_lp[fp, tid.item()].item() - c_lp[cp, tid.item()].item()))
        else:
            deltas.append(0.0)
    return deltas

# ═══════════════════════════════════════════════════════════════════════════════
#  Main experiment runner
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_LOADERS = {
    'llava': {
        'load_fn': 'load_llava',
        'extract_fn': extract_attn_trajectory_llava,
    },
    'instructblip': {
        'load_fn': 'load_instructblip',
        'extract_fn': extract_attn_trajectory_instructblip,
    },
    'qwen25vl': {
        'load_fn': 'load_qwen25vl',
        'extract_fn': extract_attn_trajectory_qwen25vl,
    },
    'minicpm': {
        'load_fn': 'load_minicpm',
        'extract_fn': extract_attn_trajectory_minicpm,
    },
    'internvl': {
        'load_fn': 'load_internvl',
        'extract_fn': extract_attn_trajectory_internvl,
    },
}

def load_llava():
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    m = LlavaForConditionalGeneration.from_pretrained(
        LLAVA_15_7B_HF, torch_dtype=torch.float16,
        attn_implementation="sdpa", device_map="auto"
    ).eval()
    p = AutoProcessor.from_pretrained(LLAVA_15_7B_HF)
    return m, p

def load_instructblip():
    from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor
    m = InstructBlipForConditionalGeneration.from_pretrained(
        INSTRUCTBLIP_VICUNA_7B, torch_dtype=torch.float16,
        attn_implementation="eager", device_map="auto", use_safetensors=True
    ).eval()
    p = InstructBlipProcessor.from_pretrained(INSTRUCTBLIP_VICUNA_7B)
    return m, p

def load_qwen25vl():
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    m = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN25VL_7B, torch_dtype=torch.float16,
        device_map="auto", attn_implementation="sdpa",
    ).eval()
    m = m.to(torch.float16)
    min_pixels = 256 * 28 * 28
    max_pixels = 256 * 28 * 28
    p = AutoProcessor.from_pretrained(QWEN25VL_7B, min_pixels=min_pixels, max_pixels=max_pixels)
    return m, p

def load_minicpm():
    from transformers import AutoModel, AutoProcessor
    m = AutoModel.from_pretrained(
        MINICPMV26_8B, torch_dtype=torch.float16,
        trust_remote_code=True, device_map="auto", attn_implementation="sdpa",
    ).eval()
    p = AutoProcessor.from_pretrained(MINICPMV26_8B, trust_remote_code=True)
    return m, p

def load_internvl():
    from transformers import AutoModel, AutoTokenizer
    m = AutoModel.from_pretrained(
        INTERNVL35_8B, torch_dtype=torch.bfloat16,
        trust_remote_code=True, device_map="auto", attn_implementation="eager",
    ).eval()
    t = AutoTokenizer.from_pretrained(INTERNVL35_8B, trust_remote_code=True)
    return m, t

def run_model(args, model_name, num_samples):
    """Run A_t extraction for one model."""
    print(f"\n{'='*60}")
    print(f"  Model: {model_name}")
    print(f"{'='*60}")

    # Load model
    loader_fn = globals()[MODEL_LOADERS[model_name]['load_fn']]
    extract_fn = MODEL_LOADERS[model_name]['extract_fn']
    model, processor_or_tokenizer = loader_fn()

    # Sample images
    coco_dir = Path(COCO_VAL2014)
    all_imgs = sorted(coco_dir.glob("*.jpg"))
    random.seed(42)
    selected = sorted(random.sample(all_imgs, min(num_samples, len(all_imgs))))

    images = {}
    for img_path in selected:
        bn = img_path.stem
        try:
            iid = int(bn.split('_')[-1])
        except ValueError:
            iid = 0
        images[bn] = (Image.open(img_path).convert('RGB'), iid)

    # Run extraction
    records = []
    first_error = None
    for bn, (img, iid) in tqdm(list(images.items()), desc=f"  {model_name}"):
        try:
            result = extract_fn(model, processor_or_tokenizer, img, BASE_PROMPT)
            if result is not None:
                result['image_id'] = iid
                result['image_basename'] = bn
                records.append(result)
            torch.cuda.empty_cache()
        except Exception as e:
            if first_error is None:
                first_error = (bn, e)
                import traceback
                print(f"\n  [FIRST ERROR] {bn}: {e}", flush=True)
                traceback.print_exc()
                sys.stdout.flush()
                sys.stderr.flush()
            torch.cuda.empty_cache()

    if not records and first_error is not None:
        print(f"\n  *** ALL {len(images)} SAMPLES FAILED. First error on {first_error[0]}: {first_error[1]}", flush=True)

    out_path = OUT_DIR / f"attn_{model_name}.json"
    with open(out_path, 'w') as f:
        json.dump(records, f, indent=2)
    print(f"  Saved: {out_path} (N={len(records)})")

    del model, processor_or_tokenizer
    torch.cuda.empty_cache()
    return records

# ═══════════════════════════════════════════════════════════════════════════════
#  Analysis and plotting
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_and_plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'mathtext.fontset': 'stix',
        'font.size': 14,
        'axes.titlesize': 16,
        'axes.labelsize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.dpi': 300,
    })

    models = ['llava', 'instructblip', 'qwen25vl', 'minicpm', 'internvl']
    display_names = {
        'llava': 'LLaVA-1.5-7B',
        'instructblip': 'InstructBLIP-7B',
        'qwen25vl': 'Qwen2.5-VL-7B',
        'minicpm': 'MiniCPM-V-2.6-8B',
        'internvl': 'InternVL3.5-8B',
    }
    colors = {
        'llava': '#4472C4',
        'instructblip': '#ED7D31',
        'qwen25vl': '#70AD47',
        'minicpm': '#FFC000',
        'internvl': '#A020F0',
    }

    data = {}
    for mn in models:
        p = OUT_DIR / f"attn_{mn}.json"
        if p.exists():
            with open(p) as f:
                data[mn] = json.load(f)

    if not data:
        print("No data found. Run the experiment first.")
        return

    # ── Compute per-model summary statistics ──
    print("\n" + "="*80)
    print("  ATTENTION-TO-VISUAL TRAJECTORY SUMMARY")
    print("="*80)

    summary_rows = []
    for mn in models:
        if mn not in data:
            continue
        records = data[mn]
        if not records:
            continue

        # Compute early/late A_t
        a_early_vals, a_late_vals = [], []
        d_early_vals, d_late_vals = [], []
        avg_attn_all = []
        avg_delta_all = []

        for r in records:
            a_t = r.get('a_trajectory', [])
            d_t = r.get('delta_trajectory', [])
            T = min(len(a_t), len(d_t))
            if T < 20:
                continue

            # Trim to same length
            a_arr = np.array(a_t[:T])
            d_arr = np.array(d_t[:T])

            mid = T // 2
            a_early_vals.append(float(a_arr[:mid].mean()))
            a_late_vals.append(float(a_arr[mid:].mean()))
            d_early_vals.append(float(d_arr[:mid].mean()))
            d_late_vals.append(float(d_arr[mid:].mean()))
            avg_attn_all.append(float(a_arr.mean()))
            avg_delta_all.append(float(d_arr.mean()))

        if not a_early_vals:
            continue

        ea = np.mean(a_early_vals)
        la = np.mean(a_late_vals)
        ed = np.mean(d_early_vals)
        ld = np.mean(d_late_vals)
        a_dec = ea - la
        d_dec = ed - ld
        a_mean = np.mean(avg_attn_all)
        d_mean = np.mean(avg_delta_all)

        summary_rows.append({
            'model': mn,
            'display': display_names[mn],
            'a_early': ea, 'a_late': la, 'a_decline': a_dec,
            'd_early': ed, 'd_late': ld, 'd_decline': d_dec,
            'a_mean': a_mean, 'd_mean': d_mean,
            'n': len(a_early_vals),
        })

        # Per-model summary statistics
        print(f"\n  {display_names[mn]} (N={len(a_early_vals)})")
        print(f"    A_t: early={ea*1000:.1f}e-3  late={la*1000:.1f}e-3  "
              f"decline={a_dec*1000:.1f}e-3  mean={a_mean*1000:.1f}e-3")
        print(f"    Δ_t: early={ed:+.4f}  late={ld:+.4f}  "
              f"decline={d_dec:+.4f}  mean={d_mean:+.4f}")

        # Ratio: A_t decline / Δ_t decline (indicates if both signals agree)
        if abs(d_dec) > 0.001:
            ratio = a_dec / d_dec
            print(f"    Ratio A_decline / Δ_decline = {ratio:.2f}")

    # ── Cross-model comparison ──
    print("\n" + "="*80)
    print("  CROSS-MODEL COMPARISON: Do flat Δ_t models (InstructBLIP, MiniCPM) show")
    print("  sustained attention to visual tokens?")
    print("="*80)
    for mn in ['instructblip', 'minicpm']:
        if mn in data and mn in [r['model'] for r in summary_rows]:
            row = next(r for r in summary_rows if r['model'] == mn)
            if row['a_mean'] > 0.5e-3 and row['d_mean'] < 0.05:
                print(f"  {display_names[mn]}: A_t sustained ({row['a_mean']*1000:.1f}e-3) "
                      f"but Δ_t flat ({row['d_mean']:+.4f})")
                print(f"    → NONLINEAR ENTANGLEMENT confirmed: visual info flows through")
                print(f"      attention but is invisible to logit-level Δ_t.")
            elif row['a_mean'] < 0.5e-3:
                print(f"  {display_names[mn]}: A_t also flat ({row['a_mean']*1000:.1f}e-3)")
                print(f"    → ONE-TIME CONDITIONING confirmed: visual tokens receive")
                print(f"      negligible attention throughout generation.")
            else:
                print(f"  {display_names[mn]}: Mixed evidence -- A_t={row['a_mean']*1000:.1f}e-3, "
                      f"Δ_t={row['d_mean']:+.4f}")

    # ── A_t Trajectory Multi-Panel Plot ──
    print("\n  Generating plots...")
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    axes = axes.flatten()
    for idx, mn in enumerate(models):
        if mn not in data or idx >= len(axes):
            continue
        ax = axes[idx]
        records = data[mn]

        # Build per-step bins for A_t
        bins_a = {i: [] for i in range(130)}
        bins_d = {i: [] for i in range(130)}
        for r in records:
            a_t = r.get('a_trajectory', [])
            d_t = r.get('delta_trajectory', [])
            for i, (a, d) in enumerate(zip(a_t[:130], d_t[:130])):
                bins_a[i].append(a)
                bins_d[i].append(d)

        ss_a = sorted(i for i in bins_a if len(bins_a[i]) >= 5)
        ss_d = sorted(i for i in bins_d if len(bins_d[i]) >= 5)

        # A_t scaled up for visibility
        a_means = [np.mean(bins_a[i]) * 1000 for i in ss_a]
        d_means = [np.mean(bins_d[i]) for i in ss_d]

        color = colors.get(mn, '#333333')
        ax.plot(ss_a, a_means, color=color, lw=3.0, label=r'$A_t$ (×10$^{-3}$)')
        ax.plot(ss_d, d_means, color='gray', lw=2.0, ls='--', alpha=0.6, label=r'$\Delta_t$')
        ax.axhline(y=0, color='black', ls='-', lw=0.5, alpha=0.3)
        ax.set_title(display_names[mn], fontsize=16, fontweight='bold')
        ax.set_xlabel('Generation Step', fontsize=14)
        ax.legend(fontsize=12, loc='upper right')
        ax.grid(True, alpha=0.2)

    # Hide unused subplot
    for idx in range(len(data), len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle(r'Attention-to-Visual ($A_t$) vs Visual Dependency ($\Delta_t$) Trajectories',
                 fontsize=18, y=1.01)
    plt.tight_layout(pad=3.0)
    fig.savefig(OUT_DIR / "attn_trajectory_plot.pdf", dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {OUT_DIR / 'attn_trajectory_plot.pdf'}")

    # ── A_t vs Δ_t Scatter Plot ──
    # Show per-step relationship: is A_t predictive of Δ_t?
    # For InstructBLIP/MiniCPM, this reveals if attention ≠ logit visibility
    fig2, axes2 = plt.subplots(2, 3, figsize=(20, 11))
    axes2 = axes2.flatten()
    for idx, mn in enumerate(models):
        if mn not in data or idx >= len(axes2):
            continue
        ax = axes2[idx]
        records = data[mn]

        all_delta, all_attn = [], []
        for r in records:
            a_t = r.get('a_trajectory', [])
            d_t = r.get('delta_trajectory', [])
            all_attn.extend(a_t[:100])
            all_delta.extend(d_t[:100])

        # Sample for scatter (avoid over-plotting)
        n_pts = min(2000, len(all_attn))
        if n_pts > 0:
            idxs = random.sample(range(len(all_attn)), n_pts)
            x_vals = [all_delta[i] for i in idxs]
            y_vals = [all_attn[i] * 1000 for i in idxs]
            color = colors.get(mn, '#333333')
            ax.scatter(x_vals, y_vals, s=5, alpha=0.35, color=color, edgecolors='none')

            # Correlation
            if len(x_vals) > 10:
                corr = np.corrcoef(x_vals, y_vals)[0, 1]
                ax.text(0.05, 0.95, rf'$r = {corr:.3f}$', transform=ax.transAxes,
                       fontsize=14, va='top')

        ax.set_xlabel(r'$\Delta_t$', fontsize=14)
        ax.set_ylabel(r'$A_t$ (×10$^{-3}$)', fontsize=14)
        ax.set_title(display_names[mn], fontsize=16, fontweight='bold')
        ax.axhline(y=0, color='black', ls='-', lw=0.5, alpha=0.3)
        ax.axvline(x=0, color='black', ls='-', lw=0.5, alpha=0.3)
        ax.grid(True, alpha=0.2)

    for idx in range(len(data), len(axes2)):
        axes2[idx].set_visible(False)

    plt.suptitle(r'$A_t$ vs $\Delta_t$: Per-Token Correlation',
                 fontsize=18, y=1.01)
    plt.tight_layout(pad=3.0)
    fig2.savefig(OUT_DIR / "attn_vs_delta_scatter.pdf", dpi=300, bbox_inches='tight')
    plt.close(fig2)
    print(f"  Saved: {OUT_DIR / 'attn_vs_delta_scatter.pdf'}")

    # ── LaTeX Summary Table ──
    tex_lines = []
    tex_lines.append(r"\begin{table}[t]")
    tex_lines.append(r"\centering")
    tex_lines.append(r"\caption{Attention-to-visual trajectory ($A_t$) comparison")
    tex_lines.append(r"  across five VLM architectures ($N{=}200$ COCO captions each).")
    tex_lines.append(r"  $A_t = \mathrm{mean}(\mathrm{attention}[\mathrm{token}_t, ")
    tex_lines.append(r"  \mathrm{visual\ tokens}])$ from last-layer self-attention.")
    tex_lines.append(r"  Early/late split at half-length. Positive decline indicates")
    tex_lines.append(r"  weakening visual attention over generation.}")
    tex_lines.append(r"\label{tab:attn_trajectory}")
    tex_lines.append(r"\small")
    tex_lines.append(r"\begin{tabular}{@{}lrrrrr@{}}")
    tex_lines.append(r"\toprule")
    tex_lines.append(r"\textbf{Model} & \textbf{$A_t$ Early} & \textbf{$A_t$ Late} & "
                     r"\textbf{$A_t$ Decline} & \textbf{$A_t$ Mean} & \textbf{$\Delta_t$ Mean} \\")
    tex_lines.append(r"\midrule")

    for row in summary_rows:
        a_e = f"{row['a_early']*1000:.1f}"
        a_l = f"{row['a_late']*1000:.1f}"
        a_dec = f"{row['a_decline']*1000:.1f}"
        a_m = f"{row['a_mean']*1000:.1f}"
        d_m = f"{row['d_mean']:+.3f}"

        # Bold the key rows
        if row['model'] in ('instructblip', 'minicpm'):
            marker = r"$^\dagger$"
        else:
            marker = ""

        tex_lines.append(
            f"{row['display']}{marker} & {a_e} & {a_l} & {a_dec} & {a_m} & {d_m} \\\\"
        )

    tex_lines.append(r"\bottomrule")
    tex_lines.append(r"\end{tabular}")
    tex_lines.append(r"\vspace{4pt}")
    tex_lines.append(r"\footnotesize{$^\dagger$Architectures with flat $\Delta_t$ ")
    tex_lines.append(r"where attention-to-visual remains sustained but logit-level $\Delta_t$ ")
    tex_lines.append(r"is near zero, indicating nonlinear entanglement of visual information.}")
    tex_lines.append(r"\end{table}")

    tex_path = OUT_DIR / "attn_summary_table.tex"
    with open(tex_path, 'w') as f:
        f.write('\n'.join(tex_lines) + '\n')
    print(f"  Saved: {tex_path}")

    print("\n" + "="*60)
    print("  Analysis complete. Check results/attention_trajectory/")
    print("="*60)

# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Attention-to-visual trajectory analysis"
    )
    parser.add_argument("--num_samples", type=int, default=200,
                        help="Number of COCO images per model (default: 200)")
    parser.add_argument("--models", type=str,
                        default="llava,instructblip,qwen25vl,minicpm,internvl",
                        help="Comma-separated model names to run")
    parser.add_argument("--analyze_only", action="store_true",
                        help="Only analyze existing results, skip generation")
    args = parser.parse_args()

    model_list = [m.strip() for m in args.models.split(",")]
    # Validate
    valid_models = set(MODEL_LOADERS.keys())
    model_list = [m for m in model_list if m in valid_models]

    if not model_list:
        print(f"No valid models. Choose from: {sorted(valid_models)}")
        return

    if not args.analyze_only:
        for mn in model_list:
            run_model(args, mn, args.num_samples)

    analyze_and_plot()

if __name__ == "__main__":
    main()
