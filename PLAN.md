# Plan: Retool autoresearch for Flux LoRA Concept Training

## Overview

Retool the autoresearch autonomous experimentation framework to optimize **Flux LoRA training for concept reproduction** (people, objects, styles). Build on top of [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) for the training backend. Preserve autoresearch's core innovation: an AI agent that autonomously experiments with hyperparameters in fixed-budget runs, keeping improvements and discarding failures.

### Key Decisions
- **Base model**: Flux (via ai-toolkit)
- **Time budget**: 10 minutes per run (up from 5)
- **Evaluation**: Hybrid — embedding metrics (CLIP-I, DINO, CLIP-T) for keep/discard decisions + vision-LLM judge for diagnostic feedback
- **Training backend**: ai-toolkit (YAML-driven, extension system, already handles Flux LoRA)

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
- `open_clip_torch` (for CLIP-I, CLIP-T)
- `torch` (keep, update if needed)
- `torchvision`
- `Pillow`
- `bitsandbytes` (8-bit quantization)
- `optimum-quanto` (quantization)
- `lycoris-lora` (LoRA variants)
- `anthropic` or `openai` (for vision-LLM judge, depending on preference)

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
TIME_BUDGET = 600          # 10 minutes
MIN_IMAGES = 5             # minimum concept images
EVAL_PROMPTS = [...]       # fixed prompts for evaluation generation
EVAL_SEEDS = [42, 137, 256, 512]  # fixed seeds for reproducibility
EVAL_NUM_IMAGES = 8        # images generated per evaluation
CLIP_MODEL = "ViT-L/14"   # for CLIP-I and CLIP-T
DINO_MODEL = "dinov2_vitl14"  # for DINO similarity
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

#### Embedding Metrics (fast, deterministic — the "val_bpb equivalent")

```python
def compute_clip_i(generated_images, reference_images) -> float:
    """CLIP ViT-L/14 image embeddings cosine similarity"""

def compute_dino(generated_images, reference_images) -> float:
    """DINOv2 ViT-L/14 image embeddings cosine similarity"""

def compute_clip_t(generated_images, prompts) -> float:
    """CLIP text-image alignment score"""

def composite_score(clip_i, dino, clip_t) -> float:
    """Weighted average: 0.4*CLIP_I + 0.4*DINO + 0.2*CLIP_T"""
```

#### Vision-LLM Judge (slow, rich — diagnostic signal)

Called selectively: on improvements, or every Nth run:

```python
def vision_llm_judge(generated_images, reference_images, prompt_used) -> dict:
    """
    Send image grid + references to Claude/GPT-4V.
    Structured rubric:
    - concept_fidelity (1-10): Does the generated image capture the concept?
    - detail_accuracy (1-10): Are fine details (texture, color, shape) correct?
    - prompt_adherence (1-10): Does the image match the prompt beyond the concept?
    - artifacts (1-10): Freedom from LoRA artifacts (color shifts, distortion)
    - diagnostic: Free-text description of what's working and what's not
    Returns JSON with scores + diagnostic text.
    """
```

**Output format** (printed, analogous to current val_bpb summary):
```
---
composite_score:   0.7234
clip_i:            0.7512
dino:              0.6891
clip_t:            0.7300
training_seconds:  600.1
total_seconds:     640.3
peak_vram_mb:      23500.0
num_steps:         1200
lora_rank:         16
---
```

**Effort**: ~2-3 days (embedding metrics: 1 day, vision-LLM judge: 1-2 days)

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

## What you CANNOT modify:
- prepare.py (dataset, evaluation, constants)
- evaluate.py (evaluation pipeline)
- The base Flux model choice
- The concept image dataset

## The goal: maximize composite_score
Higher is better (inverse of val_bpb convention).
composite_score = 0.4*CLIP_I + 0.4*DINO + 0.2*CLIP_T

## Results logging
commit  composite_score  clip_i  dino  clip_t  memory_gb  status  description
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
- CLIP-I / DINO / CLIP-T breakdown over time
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
| evaluate.py (embedding metrics) | 1.5 | CLIP-I, DINO, CLIP-T computation |
| evaluate.py (vision-LLM judge) | 1.5 | API integration, rubric design, structured output |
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
| 10-min budget too short for meaningful Flux LoRA training | High | May need 15-20 min; make TIME_BUDGET easily adjustable |
| VRAM pressure (Flux is large, even quantized) | High | 8-bit quantization, gradient checkpointing, latent caching |
| Embedding metrics don't correlate well with perceived quality for specific concept | Medium | Vision-LLM judge provides fallback signal; weights in composite score are tunable |
| Vision-LLM API costs add up over many autonomous runs | Low | Only call on improvements or every Nth run; can be disabled |
| Agent experiments are less diverse than text-LLM (fewer knobs to turn) | Medium | Expand search space: layer selection, network type, augmentation, prompt engineering |

---

## Open Questions

1. **Which Flux variant?** FLUX.1-dev (best quality, non-commercial) vs FLUX.1-schnell (Apache 2.0, experimental training) vs FLUX.2-dev (newer, 24B text encoder)?
2. **Vision-LLM provider**: Claude (via Anthropic API) vs GPT-4V (via OpenAI API)? Claude is natural given the autoresearch context.
3. **Concept dataset convention**: Should `prepare.py` expect a specific folder structure (e.g., `datasets/<concept_name>/images/` + `datasets/<concept_name>/captions/`)?
4. **Should the agent be allowed to modify evaluation prompts?** Current design says no (fixed in prepare.py), but prompt engineering for the concept is part of LoRA quality.
