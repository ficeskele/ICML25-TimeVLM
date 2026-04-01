# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

TimeVLM (ICML 2025) integrates Vision-Language Models with time series forecasting. It converts 1D time series into 2D images, feeds them through pre-trained VLMs (CLIP/BLIP2/ViLT), and fuses the multimodal embeddings with temporal patch features for prediction.

Paper: https://arxiv.org/abs/2502.04395

## Environment Setup

```bash
conda activate Time-VLM   # Python 3.10, PyTorch 2.2.2+cu121
export TOKENIZERS_PARALLELISM=false
```

## Running Experiments

Single experiment:
```bash
python -u run.py \
  --task_name long_term_forecast --is_training 1 \
  --model TimeVLM --data ETTh1 --vlm_type clip \
  --root_path ./dataset/ --data_path ETTh1.csv \
  --seq_len 512 --pred_len 96 --d_model 32 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --image_size 56 --periodicity 24 --gpu 0
```

Batch experiments via scripts (all use `gpu=0`):
```bash
bash ./scripts/TimeVLM_long_1.0p.sh    # Long-term, full data
bash ./scripts/TimeVLM_long_0.1p.sh    # Few-shot, 10% data
bash ./scripts/TimeVLM_short.sh        # Short-term (M4 dataset)
bash ./scripts/TimeVLM_transfer.sh     # Zero-shot cross-dataset
```

Logs go to `logs/`, checkpoints to `checkpoints/`, results to `results/`.

## Architecture

### Execution Flow

```
run.py (arg parsing, task routing)
  → exp/exp_*.py (training/validation/test loops)
    → src/TimeVLM/model.py (core model)
      → layers/ (image conversion, patch embedding, cross-attention)
      → src/TimeVLM/vlm_manager.py (VLM abstraction)
    → data_provider/ (dataset loading)
    → utils/ (metrics, early stopping, LR scheduling)
```

### Core Model (src/TimeVLM/model.py) — Two Parallel Branches

**Temporal Branch:**
1. Input normalization (mean-centering + stdev scaling with `norm_const`)
2. Patch embedding (`layers/Embed.py:PatchEmbedding`): unfold seq into overlapping patches → linear project to `d_model`
3. Memory bank (`PatchMemoryBank`): circular buffer storing patch features, retrieves top-K similar patches
4. Local memory (MLP over retrieved patches) + global memory (self-attention over all patches)
5. Optional gating to fuse local/global memory

**Multimodal Branch:**
1. Time series → image: either simple (reshape by periodicity + interpolate) or learnable (1D conv over [raw, FFT, periodic encodings] → 2D conv → interpolate)
2. Time series → text: statistical summary prompt via `layers/TimeSeires_To_Text.py` (note the typo in filename)
3. VLM processing: `VLMManager.process_inputs()` returns `(image_embeds, text_embeds)`
4. Concatenate and project through multimodal MLP

**Fusion:**
- Cross-modal attention (temporal as query, multimodal as key/value)
- Gated prediction fusion: weighted combination of memory-head and multimodal-head outputs
- Output denormalization

### VLM Manager (src/TimeVLM/vlm_manager.py)

Factory for 4 VLM backends with unified `process_inputs(images, text)` interface:
- **CLIP**: `openai/clip-vit-base-patch32`, hidden=512, max_text=77
- **BLIP2**: `Salesforce/blip2-opt-2.7b`, hidden=2560, max_text=1024
- **ViLT**: `dandelin/vilt-b32-finetuned-coco`, hidden=768, max_text=40
- **Custom**: ViT-base + BERT-base (`vlm_custom.py`), hidden=768

Models are loaded from local cache first, then downloaded. Gradients frozen unless `finetune_vlm=True`.

### Data Pipeline (data_provider/)

`data_factory.py` maps dataset names to loader classes. Key datasets:
- `ETTh1`/`ETTh2` → `Dataset_ETT_hour` (fixed 12:4:4 month splits)
- `ETTm1`/`ETTm2` → `Dataset_ETT_minute`
- `custom` → `Dataset_Custom` (Weather, Electricity, Traffic use this with 0.7/0.1/0.2 splits)
- `m4` → `Dataset_M4` (short-term, seasonal patterns)

Each sample yields: `(batch_x, batch_y, batch_x_mark, batch_y_mark)` where marks are time features.

Dataset CSVs live in `./dataset/` as symlinks to subdirectories (e.g., `ETTh1.csv → ETT-small/ETTh1.csv`).

### Experiment Classes (exp/)

All inherit `Exp_Basic`. Seven task types: `long_term_forecast`, `short_term_forecast`, `few_shot_forecast`, `zero_shot_forecast`, `imputation`, `anomaly_detection`, `classification`. Each implements `_build_model()`, `_get_data()`, `train()`, `vali()`, `test()`.

Training uses: MSE loss, Adam optimizer, early stopping (patience=5), cosine/step LR scheduling, optional AMP.

## Key Parameters

| Parameter | Impact | Notes |
|-----------|--------|-------|
| `d_model` | Most important hyperparameter | 32-512, varies per dataset/pred_len |
| `periodicity` | Controls image reshaping | ETTh: 24, ETTm: 96, Weather: 144 |
| `image_size` | VLM input resolution | Default 56 |
| `norm_const` | Normalization strength | Default 0.4 |
| `use_mem_gate` | Memory fusion strategy | True for longer horizons |
| `vlm_type` | VLM backbone choice | Default: clip |
| `percent` | Training data fraction | 1.0=full, 0.1=few-shot |

## Dataset Periodicities

ETTh1/h2: 24, ETTm1/m2: 96, Weather: 144, Electricity: 24, Traffic: 24, M4: varies by frequency.

## Evaluation Metrics

`utils/metrics.py`: MSE, MAE, RMSE, MAPE, MSPE. Optional DTW (`--use_dtw`), very slow.
