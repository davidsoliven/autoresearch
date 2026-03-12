# Plan: Retool autoresearch for Flux LoRA Concept Training

## Overview

Retool the autoresearch autonomous experimentation framework to optimize **Flux LoRA training for concept reproduction** (people, objects, styles). Build on top of [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) for the training backend. Preserve autoresearch's core innovation: an AI agent that autonomously experiments with hyperparameters in fixed-budget runs, keeping improvements and discarding failures.

### Key Decisions
- **Base model**: FLUX.2 [dev] (32B) on DGX Spark (RTX PRO 6000 + 128GB unified memory)
- **Time budget**: 10 minutes per run (configurable; ~600-1200 steps at batch 1)
- **Evaluation**: Hybrid — embedding metrics (DINO, DreamSim, CLIP-T) for keep/discard + local vision-LLM (Qwen2.5-VL-72B) for diagnostics, with Gemini 3 as cloud fallback
- **Training backend**: ai-toolkit (YAML-driven, extension system, already handles Flux LoRA)
- **Vision-LLM judge**: Local-first — Qwen/Qwen2.5-VL-72B-Instruct via HuggingFace/vLLM; Google Gemini 3 API as fallback when local scores feel off
- **Dataset convention**: `datasets/<concept_name>/` with images + optional .txt caption files
- **Agent can modify eval prompts**: Yes — prompt engineering for the concept is part of LoRA quality

### Hardware: DGX Spark
- GPU: RTX PRO 6000 (24GB VRAM, but unified memory up to 128GB)
- Flux 32B quantized to 8-bit fits comfortably with unified memory
- Qwen2.5-VL-72B can run locally on the same machine (quantized, when GPU is free between training runs)
- Key advantage: unified memory means less VRAM pressure than typical 24GB consumer cards

---

## Architecture: What Changes, What Stays

### Stays (the autoresearch shell)
- `program.md` — agent directives, rewritten for diffusion LoRA
- `results.tsv` — experiment tracking log, new columns
- The autonomous loop: modify config → train → evaluate → keep/discard → repeat
- Git-based experiment management (branch per run series, reset on failure)

### Replaced (the training internals)
- `train.py` → `train.py` (complete rewrite — wraps ai-toolkit)
- `prepare.py` → `prepare.py` (complete rewrite — image dataset + captioning + evaluation)
- `pyproject.toml` → new dependency set (diffusers, transformers, peft, open_clip, etc.)

### New
- `evaluate.py` — automated evaluation pipeline (embedding metrics + vision-LLM judge)
- `config/` — YAML config templates for ai-toolkit
- `datasets/` — convention for concept image folders

---

## File-by-File Plan

### 1. `pyproject.toml` — Dependency overhaul

Replace the current text-LLM dependencies with the diffusion stack:

**Remove**: `kernels`, `rustbpe`, `tiktoken`

**Add**:
- `ai-toolkit` (git submodule or vendored — it's not pip-installable in the standard sense, so we may need to add it as a submodule and import from it, or vendor its key modules)
- `diffusers` (pinned to ai-toolkit's required commit)
- `transformers>=4.57`
- `peft`
- `accelerate`
- `safetensors`
- `open_clip_torch` (for CLIP-T)
- `dreamsim` (perceptual similarity — 96.2% human agreement)
- `lpips` (perceptual diversity metric)
- `torch` (keep, update if needed)
- `torchvision`
- `Pillow`
- `bitsandbytes` (8-bit quantization)
- `optimum-quanto` (quantization)
- `lycoris-lora` (LoRA variants)
- `vllm` or `transformers` (for local Qwen2.5-VL-72B inference)
- `google-genai` (for Gemini 3 cloud fallback judge)

**Effort**: ~0.5 day. Main risk: ai-toolkit's dependency on a specific diffusers commit hash.

### 2. `prepare.py` — Image Dataset & Evaluation Setup

Complete rewrite. New responsibilities:

```
prepare.py
├── download/verify concept images
├── auto-caption images (BLIP-2 or user-provided .txt files)
├── validate dataset (min images, resolution checks, format checks)
├── pre-encode latents (VAE encode, cache to disk — saves VRAM during training)
├── pre-encode text prompts (cache CLIP/T5 embeddings)
└── setup evaluation reference embeddings (CLIP-I, DINO precomputed for reference set)
```

**Key constants** (analogous to current `MAX_SEQ_LEN`, `TIME_BUDGET`):
```python
TIME_BUDGET = 600          # 10 minutes (configurable — agent may propose longer)
MIN_IMAGES = 5             # minimum concept images
EVAL_PROMPTS = [...]       # default prompts (agent CAN modify in train.py)
EVAL_SEEDS = [42, 137, 256, 512]  # fixed seeds for reproducibility
EVAL_NUM_IMAGES = 8        # images generated per evaluation
CLIP_MODEL = "ViT-L/14"   # for CLIP-T
DINO_MODEL = "dinov2_vitl14"  # for DINO similarity
FLUX_MODEL = "black-forest-labs/FLUX.2-dev"  # base model
VLM_LOCAL = "Qwen/Qwen2.5-VL-72B-Instruct"  # local vision-LLM judge
VLM_CLOUD = "gemini-3"    # cloud fallback judge
```

**Exports** (used by train.py and evaluate.py):
- `TIME_BUDGET`
- `get_dataset_path()` → path to prepared concept folder
- `get_reference_embeddings()` → precomputed CLIP/DINO embeddings of reference images
- `get_eval_prompts()` → evaluation prompt list

**Effort**: ~1.5 days

### 3. `evaluate.py` — Automated Evaluation Pipeline (NEW)

This is the core innovation layer autoresearch adds on top of ai-toolkit.

```python
def evaluate_lora(lora_path, reference_dir, eval_prompts, eval_seeds):
    """
    1. Load base Flux model + trained LoRA
    2. Generate EVAL_NUM_IMAGES images using fixed prompts/seeds
    3. Compute embedding metrics against reference images
    4. Optionally call vision-LLM judge for diagnostics
    5. Return composite score + diagnostic text
    """
```

#### Metric Landscape (research findings)

The evaluation research surfaced a richer set of options than initially considered:

| Metric | What it measures | Human correlation | Speed | Notes |
|--------|-----------------|-------------------|-------|-------|
| **DINO/DINOv2** | Subject identity fidelity | Good — DreamBooth's primary metric | Fast | Self-supervised; better at fine-grained identity than CLIP |
| **CLIP-I** | Semantic image similarity | Moderate | Fast | Weaker for identity (collapses similar subjects) |
| **CLIP-T** | Prompt adherence | Moderate | Fast | Standard text-image alignment |
| **DreamSim** | Perceptual similarity (ensemble) | **96.2% human agreement** | Fast | Ensemble of CLIP+OpenCLIP+DINO, LoRA-finetuned on human triplets |
| **VQAScore** | Text-image alignment | **Outperforms CLIPScore and GPT-4V** | Fast | VQA-based; best published prompt fidelity metric |
| **DiffSim** | Visual similarity via denoising UNet | Surpasses CLIP and DINOv2 | Slow | Uses diffusion model itself; novel but compute-heavy |
| **LPIPS** | Low-level perceptual difference | Good for visual realism | Fast | Complements high-level metrics |
| **FaceSim (ArcFace)** | Face identity specifically | Excellent for faces | Fast | Only relevant for person concepts |
| **FID/KID** | Distribution quality | Poor for small sets | Needs many samples | Requires 5K+ images; not practical per-run |

**Key finding**: No single metric is sufficient. The LyCORIS framework (ICLR 2024) separates evaluation into fidelity, controllability, diversity, and base model preservation — using different metrics for each axis.

**Key finding**: The community has no widely adopted fully-automated evaluation pipeline. Most practitioners rely on visual inspection of sample grids. This is exactly the gap autoresearch fills.

#### Recommended Metric Stack

**Tier 1 — Primary composite score (fast, every run):**
```python
def compute_dino(generated_images, reference_images) -> float:
    """DINOv2 ViT-L/14 cosine similarity — best single identity metric"""

def compute_dreamsim(generated_images, reference_images) -> float:
    """DreamSim perceptual similarity — 96.2% human agreement"""

def compute_clip_t(generated_images, prompts) -> float:
    """CLIP text-image alignment — prompt adherence"""

def composite_score(dino, dreamsim, clip_t) -> float:
    """0.35*DINO + 0.35*DreamSim + 0.3*CLIP_T"""
```

DreamSim replaces CLIP-I — it's strictly better (ensembles CLIP+DINO+OpenCLIP, fine-tuned on human judgments, pip-installable).

**Tier 2 — Supplementary metrics (fast, logged but not in composite):**
```python
def compute_lpips_diversity(generated_images) -> float:
    """Average LPIPS between generated image pairs — diversity check"""

def compute_facesim(generated_images, reference_images) -> float:
    """ArcFace cosine similarity — only for person concepts, optional"""
```

**Tier 3 — Vision-LLM judge (local-first, selective):**

Called on improvements or every Nth run. Based on OpenSubject (Dec 2025) rubric pattern.

**Primary: Qwen2.5-VL-72B-Instruct (local)**
- Runs on DGX Spark via vLLM or transformers when GPU is free (between training runs)
- Quantized to 4-bit fits in ~40GB — feasible with unified memory
- Zero API cost, no network latency, unlimited calls
- Can run evaluation while next training config is being prepared

**Fallback: Google Gemini 3 (cloud)**
- When local scores feel off or for periodic calibration
- Cross-validates local judge to catch systematic biases
- API cost is minimal when used selectively

```python
def vision_llm_judge(generated_images, reference_images, prompt_used,
                     provider="local") -> dict:
    """
    Local-first vision-LLM evaluation.
    provider="local" → Qwen2.5-VL-72B-Instruct via vLLM
    provider="cloud" → Google Gemini 3 API

    Structured rubric (following OpenSubject pattern):
    - identity_fidelity (0-10): Does the concept match the reference?
    - prompt_adherence (0-10): Does the image follow the prompt beyond the concept?
    - detail_accuracy (0-10): Fine details — texture, color, proportions
    - artifacts (0-10): Freedom from LoRA artifacts (color shifts, distortion, blurriness)
    - diagnostic: Free-text — what's working, what's failing, suggested direction
    Returns JSON with scores + diagnostic text.
    """
```

**Known VLM judge caveats** (from MLLM-as-a-Judge, ICML 2024):
- Best VLMs achieve ~70% human agreement, ~80% on pairwise comparisons
- High-score clustering bias (models tend to give 4/5 for everything)
- Position bias in pairwise comparisons (~40% inconsistency)
- Mitigation: structured rubric, JSON output format, average over K=3 runs
- **Local advantage**: Since Qwen is free to run, we can afford K=3 averaging on every call

#### Evaluation Time Budget

For 8 generated images per run on DGX Spark (RTX PRO 6000):
- Image generation (Flux 32B quantized): ~40-80 seconds (5-10 sec/image)
- DINOv2 + DreamSim + CLIP-T: ~5 seconds
- LPIPS diversity: ~2 seconds
- Vision-LLM judge local (when called): ~30-60 seconds (Qwen inference)
- **Total: ~1-2.5 minutes** — acceptable overhead on top of 10-min training

Note: Flux generation on DGX Spark will be slower than H100 due to RTX PRO 6000's lower compute. Unified memory helps avoid OOM but doesn't speed up inference. May want to generate at 768px for evaluation speed and reserve 1024px for final quality checks.

**Output format** (printed, analogous to current val_bpb summary):
```
---
composite_score:   0.7234
dino:              0.7512
dreamsim:          0.7891
clip_t:            0.6300
lpips_diversity:   0.4200
training_seconds:  600.1
total_seconds:     660.3
peak_vram_mb:      23500.0
num_steps:         1200
lora_rank:         16
---
```

**Effort**: ~2-3 days (embedding metrics + DreamSim: 1 day, vision-LLM judge: 1-2 days)

### 4. `train.py` — Training Script (Complete Rewrite)

Wraps ai-toolkit's training loop. Analogous to current train.py but for diffusion LoRA.

```python
"""
Autoresearch Flux LoRA training script. Single-GPU.
Usage: uv run train.py
"""

# Responsibilities:
# 1. Load/generate YAML config for ai-toolkit
# 2. Set hyperparameters (the things the agent modifies)
# 3. Launch ai-toolkit training with time budget enforcement
# 4. After training, call evaluate.py pipeline
# 5. Print summary metrics

# ---------- HYPERPARAMETERS (agent modifies these) ----------
LORA_RANK = 16
LORA_ALPHA = 16
LEARNING_RATE = 1e-4
OPTIMIZER = "adamw8bit"
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 1
RESOLUTION = [768, 1024]
CAPTION_DROPOUT = 0.05
SNR_GAMMA = 5.0
TRAIN_TEXT_ENCODER = False
# ... etc
```

**Key design choice**: The agent modifies Python constants at the top of `train.py` (same pattern as current autoresearch), and `train.py` generates the ai-toolkit YAML config programmatically from those constants. This preserves the "hack the code" workflow while leveraging ai-toolkit's YAML-driven training.

Alternative: The agent directly edits YAML config files. Simpler, but less flexible — harder to add conditional logic, computed values, etc.

**Recommendation**: Constants-in-Python approach (matches current autoresearch pattern).

**Effort**: ~2-3 days

### 5. `program.md` — Agent Directives (Rewrite)

Rewrite for diffusion LoRA experimentation. Same structure, new domain:

```markdown
## What you CAN modify in train.py:
- LoRA rank and alpha
- Learning rate and optimizer choice
- Batch size and gradient accumulation
- Resolution and aspect ratio buckets
- Caption dropout rate
- SNR gamma weighting
- Whether to train text encoder
- Network type (lora, lokr, locon, dora)
- Selective layer training (which transformer blocks get LoRA)
- Noise scheduling parameters
- Evaluation prompts (prompt engineering for the concept is fair game)
- TIME_BUDGET (can propose longer runs if justified)

## What you CANNOT modify:
- prepare.py (dataset preparation, reference embeddings)
- evaluate.py (evaluation pipeline and metrics)
- The base Flux model (FLUX.2 [dev])
- The concept image dataset itself

## The goal: maximize composite_score
Higher is better (inverse of val_bpb convention).
composite_score = 0.35*DINO + 0.35*DreamSim + 0.3*CLIP_T

## Results logging
commit  composite_score  dino  dreamsim  clip_t  memory_gb  status  description
```

**Effort**: ~0.5 day

### 6. `config/` — Template Configs

Base YAML template(s) for ai-toolkit that `train.py` generates from:

- `config/base_flux_lora.yaml` — baseline Flux LoRA config
- `config/eval_prompts.yaml` — fixed evaluation prompts for the concept

**Effort**: ~0.5 day

### 7. `analysis.ipynb` — Updated Analysis Notebook

Replace text-LLM plots with:
- Composite score progression over experiments
- DINO / DreamSim / CLIP-T breakdown over time
- Generated image grids at key checkpoints
- Vision-LLM judge diagnostic summaries
- Hyperparameter correlation analysis

**Effort**: ~1 day

---

## Integration Strategy: ai-toolkit

### Option A: Git Submodule (Recommended)
```
autoresearch/
├── ai-toolkit/          # git submodule → ostris/ai-toolkit
├── train.py             # imports from ai-toolkit
├── prepare.py
├── evaluate.py
├── program.md
└── ...
```

**Pros**: Clean separation, easy to update ai-toolkit, no vendoring mess.
**Cons**: Submodule management adds friction.

### Option B: Vendor Key Modules
Copy only the essential ai-toolkit modules into the repo.

**Pros**: Self-contained, no submodule hassle.
**Cons**: Harder to update, potential license issues, large copy.

### Option C: pip install from git
Add ai-toolkit as a git dependency in pyproject.toml.

**Pros**: Simplest integration.
**Cons**: ai-toolkit may not be cleanly pip-installable.

**Recommendation**: Option A (submodule). ai-toolkit is a large, actively developed repo — vendoring would be fragile, and pip install from git is unreliable for repos this complex.

---

## Estimated Effort Summary

| Component | Days | Notes |
|-----------|------|-------|
| pyproject.toml + ai-toolkit integration | 1 | Submodule setup, dependency resolution |
| prepare.py (dataset + captioning + caching) | 1.5 | Image pipeline, latent/text pre-encoding |
| evaluate.py (embedding metrics) | 1.5 | DINO, DreamSim, CLIP-T computation |
| evaluate.py (vision-LLM judge) | 2 | Local Qwen serving + Gemini fallback + rubric design |
| train.py (ai-toolkit wrapper) | 2.5 | Config generation, time budget, training loop |
| program.md (agent directives) | 0.5 | New search space, new rules |
| config templates | 0.5 | Base YAML, eval prompts |
| analysis.ipynb | 1 | New visualizations |
| Testing + debugging | 2.5 | End-to-end runs, VRAM tuning, metric calibration |
| **Total** | **~12-13 days** | |

---

## Risk Assessment

| Risk | Impact | Mitigation |
|------|--------|------------|
| ai-toolkit API instability (pinned to commit hashes) | Medium | Pin specific commit in submodule, test thoroughly |
| 10-min budget too short for Flux LoRA on DGX Spark | High | Unified memory spillover slows training; agent can propose longer runs; benchmark early |
| Unified memory spillover latency | Medium | Flux 32B quantized is tight in 24GB GPU; spillover to unified memory will reduce throughput |
| Embedding metrics don't correlate well with perceived quality for specific concept | Medium | Local VLM judge provides fallback signal; weights in composite score are tunable |
| Qwen VLM judge quality vs cloud models | Medium | Periodic calibration against Gemini 3; structured rubric + K=3 averaging mitigates |
| Agent experiments are less diverse than text-LLM (fewer knobs to turn) | Medium | Expand search space: layer selection, network type, augmentation, prompt engineering, eval prompts |
| Sequential eval bottleneck (train → unload → eval → unload → VLM judge) | Medium | Each phase needs full model swap; total cycle time may be 15-20 min per experiment |

---

## DGX Spark VRAM/Memory Analysis

The DGX Spark's unified memory architecture changes the VRAM calculus significantly:

| Component | VRAM (GPU) | Unified Memory | Notes |
|-----------|-----------|----------------|-------|
| Flux 32B (8-bit quantized) | ~18GB | Spillover to unified | Fits in 24GB GPU with quantization |
| LoRA adapters (rank 16) | ~50-200MB | — | Negligible |
| Training overhead (grads, optimizer) | ~2-4GB | Spillover | AdamW 8-bit states |
| Latent caching | — | ~1-2GB | Pre-encoded, loaded from disk |
| **Training total** | **~22-24GB** | **+spillover** | Tight but feasible |
| | | | |
| Qwen2.5-VL-72B (4-bit) | ~40GB | Yes | Runs during eval phase, not concurrent with training |
| Eval image generation (Flux) | ~18-20GB | Spillover | Same model, inference mode |
| DINOv2 + DreamSim + CLIP | ~2-3GB | — | Lightweight |
| **Eval total** | **~22-24GB** | **+spillover** | Sequential, not concurrent |

**Key insight**: Training and evaluation are sequential, not concurrent. The GPU only needs to hold one workload at a time. The Qwen VLM judge runs *after* training completes and the training model is unloaded.

**Risk**: Unified memory spillover will slow down training throughput compared to everything fitting in GPU VRAM. This may push effective steps/second lower, making the 10-minute budget yield fewer steps. Need to benchmark early.

## Resolved Decisions

1. ~~Which Flux variant?~~ → **FLUX.2 [dev] (32B)**
2. ~~Vision-LLM provider?~~ → **Qwen2.5-VL-72B-Instruct (local) + Gemini 3 (cloud fallback)**
3. ~~Dataset convention?~~ → **`datasets/<concept_name>/` with images + optional .txt captions**
4. ~~Agent can modify eval prompts?~~ → **Yes** — prompt engineering is part of the optimization

## Remaining Open Questions

1. **ai-toolkit integration method**: Submodule vs vendor vs pip? Need to test which actually works cleanly with DGX Spark's environment.
2. **Qwen VLM serving**: vLLM vs raw transformers? vLLM is faster but adds complexity. Raw transformers is simpler but slower. On DGX Spark with unified memory, raw transformers may be sufficient.
3. **Evaluation image resolution**: Generate at 768px (fast) or 1024px (better quality signal)? Or generate at 768px normally and 1024px for periodic deep evals?
