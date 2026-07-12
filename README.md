# Temporal Grounding Decay in Vision-Language Models

## Abstract

As generative AI increasingly mediates how machines perceive, simulate, and communicate the visual world, ensuring that deployed multimodal systems remain faithful to their sensory inputs during extended generation is a central challenge for trustworthy world simulation and communication. We identify a concrete failure mode in vision-language models (VLMs): visual grounding degrades progressively during autoregressive generation, increasing hallucination risk. We introduce the **grounding trajectory** — a continuous per-step trace of the visual dependency signal Δ_t — as a deployment-time safety monitoring primitive. Analyzing five VLM architectures at scale (N=1,000 captions per model), we uncover pronounced architecture-dependent divergence: three models (LLaVA, Qwen2.5-VL, InternVL3.5) exhibit strong early grounding that decays toward zero, creating a monitorable risk window, while two (InstructBLIP, MiniCPM) produce flat near-zero trajectories throughout, yielding a three-tier monitoring feasibility classification. We introduce Δ_t^norm, a normalized variant that amplifies the decay signal by 1.4--5.7×. As end-to-end validation, Δ_t-triggered prefix-conditioned re-grounding reduces sentence-level hallucination from 54.4% to 28.4% (a 26pp reduction on CHAIRs, N=500), while VCD and DoLa instead increase CHAIRs by +11.0pp and +19.0pp, confirming that Δ_t-based monitoring captures a distinct failure mode. Cross-task analysis shows grounding decay generalizes across captioning, VQA, and reasoning tasks. These findings establish temporal grounding analysis as an output-layer monitoring primitive supporting real-time grounding assessment, architecture-aware deployment decisions, and targeted intervention design for generative multimodal systems that simulate and communicate the visual world.

![Method Overview](asset/myway.svg)

This repository contains the code to reproduce all experiments from the paper.

## Quick Start

Before running any experiment, configure the data and model paths.

### 1. Set environment variable

All paths are resolved via `config.py`. Set:

```bash
export DATA_HOME_ROOT=/your/actual/data/path
```

### 2. Directory layout for models and datasets

Under `$DATA_HOME_ROOT`, the following layout is expected. Download only what you need for the experiments you intend to run.

**Model weights** (from HuggingFace):

```
$DATA_HOME_ROOT/
├── llava-1.5-7b-hf/                # https://huggingface.co/liuhaotian/llava-v1.5-7b
├── instructblip-vicuna-7b/         # https://huggingface.co/Salesforce/instructblip-vicuna-7b
├── Qwen2.5-VL-7B-Instruct/         # https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct
├── MiniCPM-V-2_6/                  # https://huggingface.co/openbmb/MiniCPM-V-2_6
└── InternVL3_5-8B/                 # https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF
```

**Datasets** (listed in `config.py` for completeness; adjust paths as needed):

```
$DATA_HOME_ROOT/
├── COCO2014/                              # MS-COCO 2014
│   ├── val2014/                           # validation images
│   └── annotations_trainval2014/
│       └── annotations/
│           ├── captions_val2014.json
│           ├── captions_train2014.json
│           ├── instances_val2014.json
│           └── instances_train2014.json
├── pope_coco/                             # POPE evaluation
│   ├── coco_pope_random.json
│   ├── coco_pope_popular.json
│   └── coco_pope_adversarial.json
├── MMHal-Bench/                           # MMHal-Bench
│   ├── images/
│   └── mmhal_bench.json
├── HallusionBench/                        # HallusionBench
│   ├── HallusionBench.json
│   └── hallusion_bench/
├── MMMU_Datasets/                         # MMMU benchmark
└── MMMU/
    └── mmmu/configs/llava1.5.yaml
```

Not all datasets are required by every script — only download what you need.

### 3. Install dependencies

```bash
pip install -r requirements.txt --break-system-packages

# Additional NLTK data (for CHAIR evaluation)
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"
```

### 4. Run experiments

Each script automatically reuses existing data — only missing data is generated.

```bash
# Decoding Strategy Robustness
python exp_decoding_strategies.py --num_samples 500

# Multi-Model Re-Grounding
python exp_multi_model_regrounding.py --model internvl --num_samples 200

# Prompt-Length Ablation
python exp_prompt_length_ablation.py --num_samples 500

# CHAIR Intervention
python exp_chair_intervention.py --num_samples 500

# Attention Trajectory (5 models)
python exp_attention_trajectory.py --num_samples 200

# VCD & DoLa CHAIR Comparison
python exp_chair_vcd_dola.py --num_samples 500

# Continue-Only Confound Analysis
python analysis_continue_confound.py

# Text Quality Evaluation
python eval_text_quality.py

# Latency Benchmark
python eval_latency.py
```

## Experiment Details

### Decoding Strategy Robustness

Compares three decoding strategies (beam K=3, greedy, nucleus p=0.9) to verify that the observed Δ_t trajectory is not an artifact of the decoding algorithm. Beam data is automatically reused; only greedy and nucleus are generated.

```bash
# Quick test (50 samples)
python exp_decoding_strategies.py --num_samples 50

# Full run (500 samples)
python exp_decoding_strategies.py --num_samples 500

# Analyze only existing data
python exp_decoding_strategies.py --analyze_only
```

Output: `results/decoding_strategies/`

### Multi-Model Re-Grounding

Validates the single-prompt re-grounding approach across architectures: LLaVA-1.5-7B (reused from existing intervention data) and InternVL3.5-8B (newly generated). Tests three conditions: "stay focused" (C3), "based on the image" (C4), and placebo.

**Warning**: InternVL3.5 requires ~30GB GPU memory.

```bash
# Quick test for InternVL3.5 (20 samples)
python exp_multi_model_regrounding.py --model internvl --num_samples 20

# Full run (200 samples)
python exp_multi_model_regrounding.py --model internvl --num_samples 200

# Analyze only
python exp_multi_model_regrounding.py --analyze_only
```

LLaVA data is automatically reused from existing intervention records.

Output: `results/multi_model_regrounding/`

### Prompt-Length Ablation

Compares three semantically equivalent COCO prompts of increasing length (short: 5 words, medium: 16 words, long: 28 words) to isolate prompt-length effects from genuine task effects on the Δ_t trajectory.

```bash
# Quick test (50 samples per level)
python exp_prompt_length_ablation.py --num_samples 50

# Full run (500 samples per level)
python exp_prompt_length_ablation.py --num_samples 500
```

Output: `results/prompt_length_ablation/`

## Main Experiments

### CHAIR Intervention Experiment

Compares baseline, re-grounding, and continue-only prompts using prefix-conditioned single-turn continuation. The re-grounding intervention is triggered when smoothed Δ_t drops below a threshold, aligned to the nearest sentence boundary.

```bash
# Quick test (20 samples)
python exp_chair_intervention.py --num_samples 20

# Full run (500 samples)
python exp_chair_intervention.py --num_samples 500
```

Output: `results/chair_intervention/`

### Attention Trajectory (5-model comparison)

Extracts per-step attention-to-visual tokens (A_t) and compares with Δ_t trajectories across five VLM architectures: LLaVA-1.5, InstructBLIP, Qwen2.5-VL, MiniCPM-V-2.6, and InternVL3.5. Uses post-hoc attention extraction via forward hooks on the last self-attention layer.

```bash
# All 5 models (200 samples each)
python exp_attention_trajectory.py --num_samples 200

# Single model only
python exp_attention_trajectory.py --num_samples 200 --models llava
```

Extracts per-step attention-to-visual (A_t) across LLaVA-1.5, InstructBLIP, Qwen2.5-VL, MiniCPM-V-2.6, and InternVL3.5.

Output: `results/attention_trajectory/`

### VCD & DoLa CHAIR Comparison

Compares CHAIR scores for VCD (Visual Contrastive Decoding, CVPR 2024) and DoLa (Decoding by Contrasting Layers, ICLR 2024) against the intervention methods on the same 500 COCO images.

```bash
# Quick test (20 samples)
python exp_chair_vcd_dola.py --num_samples 20

# Full run (500 samples)
python exp_chair_vcd_dola.py --num_samples 500
```

Output: `results/chair_vcd_dola/`

## Post-hoc Analyses

### Continue-Only Confound Analysis

Analyzes whether the improvement in CHAIR from intervention is driven by re-grounding or simply by the "continue" signal reducing hallucination.

```bash
python analysis_continue_confound.py
```

Reads data from `results/chair_intervention/`.

### Text Quality Evaluation

Computes quality metrics: CIDEr, Fluency (self-repetition), and Prefix-Continuation Overlap. Self-contained implementation using numpy + pycocotools.

```bash
python eval_text_quality.py
```

Output: `results/chair_eval/`

### Latency Benchmark

Measures computational overhead of dual-path Δ_t computation vs baseline generation, including strided monitoring modes (every K=5 or K=10 steps).

```bash
python eval_latency.py
```

Output: `results/chair_eval/`

## Experiment-to-Script Mapping

| Experiment | Script | Output Directory |
|------------|--------|-----------------|
| Decoding robustness | `exp_decoding_strategies.py` | results/decoding_strategies/ |
| Prompt-length ablation | `exp_prompt_length_ablation.py` | results/prompt_length_ablation/ |
| Cross-arch re-grounding | `exp_multi_model_regrounding.py` | results/multi_model_regrounding/ |
| CHAIR intervention | `exp_chair_intervention.py` | results/chair_intervention/ |
| VCD/DoLa baselines | `exp_chair_vcd_dola.py` | results/chair_vcd_dola/ |
| Attention trajectory | `exp_attention_trajectory.py` | results/attention_trajectory/ |
| Text quality analysis | `eval_text_quality.py` | results/chair_eval/ |
| Latency analysis | `eval_latency.py` | results/chair_eval/ |
| Continue confound | `analysis_continue_confound.py` | (reads chair_intervention/) |

## File Structure

```
├── config.py                           # Path configuration (edit DATA_HOME_ROOT)
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
├── common_utils/
│   └── chair_eval.py                   # CHAIR metric (shared dependency)
│
├── exp_decoding_strategies.py          # Decoding strategy robustness
├── exp_multi_model_regrounding.py      # Multi-model re-grounding
├── exp_prompt_length_ablation.py       # Prompt-length ablation
├── exp_chair_intervention.py           # CHAIR end-to-end intervention
├── exp_chair_vcd_dola.py               # VCD & DoLa CHAIR comparison
├── exp_attention_trajectory.py         # 5-model attention trajectory
├── analysis_continue_confound.py       # Continue confound analysis
├── eval_text_quality.py                # CIDEr / Fluency / Overlap
└── eval_latency.py                     # Compute overhead benchmark
```

Note: `common_utils/chair_eval.py` is imported at runtime by `exp_chair_intervention.py`, `exp_chair_vcd_dola.py`, and `exp_prompt_length_ablation.py`.

## Hardware Requirements

- **Minimum**: 1 GPU with 24GB VRAM (e.g., RTX 3090/4090, A5000) — sufficient for LLaVA-1.5-7B experiments
- **Recommended**: 1 GPU with 40GB+ VRAM (e.g., A100) — for multi-model experiments and InternVL3.5
- **Disk**: ~15GB per model checkpoint, ~20GB for COCO 2014 dataset

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
