# TimeVLM 實驗 Pipeline 分析與階段結果

> 更新日期: 2026-04-01 | GPU: RTX 4080 SUPER 16GB | VLM: CLIP (openai/clip-vit-base-patch32)

---

## 目錄

1. [Pipeline 總覽](#1-pipeline-總覽)
2. [Stage 1: 資料載入與前處理](#stage-1-資料載入與前處理)
3. [Stage 2: Patch Embedding (時序分支)](#stage-2-patch-embedding-時序分支)
4. [Stage 3: Patch Memory Bank](#stage-3-patch-memory-bank)
5. [Stage 4: 時序 → 影像轉換 (多模態分支)](#stage-4-時序--影像轉換-多模態分支)
6. [Stage 5: 時序 → 文字轉換](#stage-5-時序--文字轉換)
7. [Stage 6: VLM 編碼 (CLIP)](#stage-6-vlm-編碼-clip)
8. [Stage 7: 跨模態融合與預測](#stage-7-跨模態融合與預測)
9. [Stage 8: 訓練迴圈](#stage-8-訓練迴圈)
10. [已完成實驗結果](#10-已完成實驗結果)
11. [訓練時間統計](#11-訓練時間統計)
12. [可優化方向摘要](#12-可優化方向摘要)

---

## 1. Pipeline 總覽

```
┌─────────────────────────────────────────────────────────────────┐
│                        Input: batch_x                           │
│                   [B, seq_len=512, n_vars]                      │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                    ┌──────▼──────┐
                    │  Normalize  │  mean-centering + stdev * norm_const(0.4)
                    └──────┬──────┘
                           │
              ┌────────────┼────────────────┐
              │                             │
     ┌────────▼────────┐          ┌─────────▼──────────┐
     │  時序分支        │          │  多模態分支          │
     │  (Temporal)     │          │  (Multimodal)       │
     │                 │          │                     │
     │  Stage 2:       │          │  Stage 4: → Image   │
     │  PatchEmbed     │          │  [B,3,56,56]        │
     │  [B*V,P,d]     │          │                     │
     │       │         │          │  Stage 5: → Text    │
     │  Stage 3:       │          │  [B] prompts        │
     │  MemoryBank     │          │                     │
     │  local+global   │          │  Stage 6: CLIP      │
     │       │         │          │  vis=[B,512]        │
     │  memory_head    │          │  txt=[B,512]        │
     │  [B,V,pred_len] │          │       │             │
     │       │         │          │  multimodal_head    │
     │       │         │          │  [B,V,pred_len]     │
     └───────┬─────────┘          └─────────┬──────────┘
              │                              │
              │    ┌──────────────────┐       │
              └────► Stage 7: Fusion  ◄──────┘
                   │ cross-attention  │
                   │ gated prediction │
                   └────────┬─────────┘
                            │
                     ┌──────▼──────┐
                     │ Denormalize │
                     └──────┬──────┘
                            │
                    Output: [B, pred_len, n_vars]
```

**關鍵檔案對照:**

| 階段 | 檔案 | 核心類別/函數 |
|------|------|-------------|
| 資料載入 | `data_provider/data_factory.py` | `data_provider()` |
| 資料集 | `data_provider/data_loader.py` | `Dataset_ETT_hour`, `Dataset_Custom` |
| 主模型 | `src/TimeVLM/model.py` | `Model`, `PatchMemoryBank` |
| Patch嵌入 | `layers/Embed.py:165-191` | `PatchEmbedding` |
| 影像轉換 | `layers/TimeSeries_To_Image.py` | `time_series_to_simple_image()` |
| 可學習影像 | `layers/Learnable_TimeSeries_To_Image.py` | `LearnableTimeSeriesToImage` |
| 文字轉換 | `src/TimeVLM/model.py:335-366` | `text_augmented_learner()` |
| VLM管理 | `src/TimeVLM/vlm_manager.py` | `VLMManager` |
| 訓練迴圈 | `exp/exp_long_term_forecasting.py` | `Exp_Long_Term_Forecast` |
| 工具函數 | `utils/tools.py` | `EarlyStopping`, `adjust_learning_rate` |

---

## Stage 1: 資料載入與前處理

**檔案:** `data_provider/data_loader.py`, `data_provider/data_factory.py`

### 流程

```
CSV 檔案
  → pd.read_csv()
  → StandardScaler (僅用 train set 的統計量 fit)
  → 固定分割 (ETTh: 12/4/4 月, custom: 70/10/20%)
  → 滑動窗口切片: (seq_x, seq_y, x_mark, y_mark)
  → DataLoader(batch_size=32, num_workers=32, shuffle=train_only)
```

### 各資料集規模

| 資料集 | 變數數 | 訓練樣本 | 驗證樣本 | 測試樣本 | Steps/epoch |
|--------|--------|---------|---------|---------|-------------|
| ETTh1  | 7      | ~8,033  | ~2,785  | ~2,785  | 252         |
| ETTh2  | 7      | ~8,033  | ~2,785  | ~2,785  | 252         |
| ETTm1  | 7      | ~34,369 | ~11,521 | ~11,521 | 1,075       |
| ETTm2  | 7      | ~34,369 | ~11,521 | ~11,521 | 1,075       |
| Electricity | 321 | ~17,837 | ~2,633 | ~5,261 | 557        |
| Traffic | 862    | ~12,089 | ~1,757 | ~3,509 | 378         |
| Weather | 21     | ~36,696 | ~5,271 | ~10,540 | 1,147      |

### 輸出張量形狀

```python
batch_x:      [32, 512, n_vars]     # 輸入序列
batch_y:      [32, 48+pred_len, n_vars]  # label_len=48 + 預測長度
batch_x_mark: [32, 512, 4]          # 時間特徵 (month, day, weekday, hour)
batch_y_mark: [32, 48+pred_len, 4]
```

### 潛在優化點

- `num_workers=32` 過高，CPU 上下文切換開銷大，建議 4-8
- StandardScaler 是全局歸一化，沒有 per-channel 或 per-window
- 沒有任何 data augmentation (augmentation_ratio=0)

---

## Stage 2: Patch Embedding (時序分支)

**檔案:** `layers/Embed.py:165-191`

### 流程

```
Input: x_norm [B, 512, n_vars]
  → 轉置: [B, n_vars, 512]
  → ReplicationPad1d(padding=8): [B, n_vars, 520]
  → unfold(patch_len=16, stride=8): [B, n_vars, n_patches, 16]
  → reshape: [B*n_vars, n_patches, 16]
  → Linear(16 → d_model): [B*n_vars, n_patches, d_model]
  → + PositionalEmbedding
  → Dropout(p)
Output: [B*n_vars, n_patches, d_model], n_vars
```

### 關鍵計算

```
n_patches = floor((512 + 8 - 16) / 8) + 2 = 65
head_nf = d_model × 65 (用於後續 prediction head)
```

### 各配置的參數量變化

| d_model | n_patches | head_nf | Patch Embed 參數 | memory_head 參數 (pred=96) |
|---------|-----------|---------|-----------------|---------------------------|
| 32      | 65        | 2,080   | 544             | 199,776                   |
| 64      | 65        | 4,160   | 1,088           | 399,456                   |
| 128     | 65        | 8,320   | 2,176           | 798,816                   |
| 256     | 65        | 16,640  | 4,352           | 1,597,536                 |
| 512     | 65        | 33,280  | 8,704           | 3,195,072                 |

### 潛在優化點

- patch_len=16 和 stride=8 是固定值，沒有根據資料集 periodicity 調整
- 可以考慮 multi-scale patching (不同 patch_len 捕捉不同粒度)
- PositionalEmbedding 是 sinusoidal，可嘗試 learnable

---

## Stage 3: Patch Memory Bank

**檔案:** `src/TimeVLM/model.py:18-81`

### 流程

```
PatchMemoryBank(max_size=100, patch_size=16, feature_dim=d_model)

Local Memory:
  query: current patches [B*V, n_patches, d_model]
  → 平均: [B*V, d_model]
  → 餘弦相似度檢索 top_k=5 個歷史 patch
  → local_memory_mlp(retrieved): [B*V, 5, d_model]
  → mean + residual

Global Memory:
  → self-attention(patches, patches, patches)
  → memory_bank.update(patches)  # 環形緩衝區

Fusion:
  if use_mem_gate:
    gate = softmax(Linear([local; global]))  # 學習權重
    fused = gate[0]*local + gate[1]*global
  else:
    fused = local + global  # 簡單相加
```

### 記憶體形狀

```python
memory_bank.patches: [100, d_model]    # 環形緩衝
memory_bank.ptr: int                    # 當前寫入位置
```

### 潛在優化點

- `max_size=100` 很小，對長序列資料可能不夠
- 檢索使用簡單的 dot-product，沒有 key-value 分離
- `update()` 用 `detach()`，記憶庫不參與梯度回傳
- `use_mem_gate` 在短 pred_len 關閉、長 pred_len 開啟 — 可以統一為 always-on

---

## Stage 4: 時序 → 影像轉換 (多模態分支)

**檔案:** `layers/TimeSeries_To_Image.py`, `layers/Learnable_TimeSeries_To_Image.py`

### 方法 A: Simple Image (預設使用 Learnable)

```
Input: x_norm [B, 512, n_vars]
  → 轉置: [B, n_vars, 512]
  → 按 periodicity 填充對齊: pad to (periodicity 的倍數)
  → reshape 2D: [B*n_vars, 1, periodicity, freq_bins]
  → bilinear interpolate: [B*n_vars, 1, 56, 56]
  → 複製 3 通道: [B*n_vars, 3, 56, 56]
  → 對 n_vars 取平均: [B, 3, 56, 56]
  → 標準化到 [0, 255] uint8
```

### 方法 B: Learnable Image (LearnableTimeSeriesToImage)

```
Input: x_norm [B, 512, n_vars]
  → 週期編碼: sin/cos(2π·t/periodicity) → [B, 512, n_vars, 2]
  → FFT 幅度: rfft → [B, 512, n_vars, 1]
  → 拼接: [raw, fft, sin, cos] → [B*n_vars, 4, 512]
  → Conv1d(4→48): [B*n_vars, 48, 512]
  → reshape: [B, 48, n_vars, 512]
  → Conv2d(48→24→3, tanh): [B, 3, n_vars, 512]
  → bilinear interpolate: [B, 3, 56, 56]
  → 標準化到 [0, 255] uint8
```

### 潛在優化點

- image_size=56 非常小 (CLIP 原生 224)，可能丟失資訊
- 變數維度在 simple 方法中被平均掉了，多變數資訊損失嚴重
- Learnable image 有額外的可訓練參數 (Conv1d + Conv2d)
- 最後的 uint8 轉換造成精度損失 (量化到 256 級)
- FFT 只用了幅度，沒用相位資訊

---

## Stage 5: 時序 → 文字轉換

**檔案:** `src/TimeVLM/model.py:335-366`

### 流程

```
對每個 batch sample:
  → 計算統計量: min, max, median, trend(上升/下降)
  → 組裝 prompt:
    "The time series is converted into an image using 1D and 2D convolutional layers,
     highlighting trends, periodic patterns, and multi-scale features for forecasting.
     Dataset: {description}.
     Task: Forecast the next {pred_len} steps using the past {seq_len} steps.
     Input statistics: min value = {min}, max value = {max}, median value = {median},
     the overall trend is {upward/downward}."
  → 截斷至 max_text_length (CLIP: 77 tokens)
```

### 實際 token 使用

CLIP 的 max_text=77 tokens 非常短。上述 prompt 模板本身就約 60-70 tokens，
統計數值幾乎被截斷。

### 潛在優化點

- prompt 過於 generic，大部分 token 浪費在固定模板文字上
- CLIP 77 token 限制下，有效統計資訊所剩無幾
- trend 只有 binary (upward/downward)，可以更細粒度
- 沒有 per-channel 統計，所有變數合併計算
- 可以嘗試更精簡的 prompt，把 token 留給數據描述

---

## Stage 6: VLM 編碼 (CLIP)

**檔案:** `src/TimeVLM/vlm_manager.py`

### 流程

```
Input: images [B, 3, 56, 56], prompts [B] strings

CLIPProcessor:
  → image preprocessing (resize to 224, normalize)
  → text tokenization (max 77 tokens)

CLIPModel (frozen, 151M params):
  → Vision Encoder (ViT-B/32): image → [B, 512]
  → Text Encoder (Transformer): text → [B, 512]

Output: vision_emb [B, 512], text_emb [B, 512]
```

### 參數統計

```
VLM (CLIP) 參數:        151,277,313 (frozen)
可訓練模型參數:          360,566 ~ 47,041,560 (依 d_model、n_vars、pred_len 變化)
總參數:                  ~151M ~ 198M
```

**VLM 佔總參數 76-99.8%，但全部 frozen，不參與訓練。**

### 潛在優化點

- CLIP 設計用於自然圖片，不是時序影像 — domain gap 大
- 56x56 輸入被 CLIPProcessor resize 到 224x224，二次插值損失
- CLIP hidden_size=512 透過 `multimodal_enhancement` 壓縮到 d_model (32-256)，資訊瓶頸
- `finetune_vlm=False`，VLM 完全不更新 — 可考慮 LoRA 或 adapter 微調
- 每個 forward pass 都要跑完整 CLIP，推理效率低

---

## Stage 7: 跨模態融合與預測

**檔案:** `src/TimeVLM/model.py:233-299`

### 流程

```
Temporal Branch:
  patch_features [B*V, 65, d_model]
    → local_memory + global_memory → fused_memory
    → flatten: [B, V, head_nf=65*d_model]
    → memory_head: Linear(head_nf → pred_len) → [B, V, pred_len]
    → temporal_head: Linear(head_nf → d_model) → [B, V, d_model]

Multimodal Branch:
  [vision_emb; text_emb] = [B, 1024]
    → multimodal_enhancement: Linear(1024 → d_model) → [B, d_model]
    → expand: [B, V, d_model]

Cross-Modal Attention:
  Q = temporal_features (L2 normalized)
  K, V = multimodal_features (L2 normalized)
  → MultiheadAttention(d_model, 4 heads)
  → LayerNorm
  → multimodal_head: Linear(d_model → pred_len) → [B, V, pred_len]

Gated Fusion:
  combined = [memory_pred; mm_pred]  [B, V, pred_len*2]
  → prediction_gate: Linear(pred_len*2 → 2) + softmax
  → fused = w1 * memory_pred + w2 * mm_pred
  → fusion_layer: Linear(pred_len*2 → pred_len)
  → + memory_pred (residual)
  → permute: [B, pred_len, V]
```

### 潛在優化點

- Cross-attention 的 Q/K/V 都做了 L2 normalize，限制了注意力的表達能力
- `multimodal_enhancement` 把 1024 維直接壓到 d_model (可能 32)，壓縮比 32:1
- prediction_gate 只有 2 個輸出權重 (memory vs multimodal)，過於簡單
- 最後有 residual skip 到 memory_pred，multimodal 的貢獻可能被稀釋
- head_nf = 65 * d_model 可能很大 (d_model=256 時 = 16,640)，memory_head 參數多

---

## Stage 8: 訓練迴圈

**檔案:** `exp/exp_long_term_forecasting.py`

### 配置

```
Optimizer:  Adam(lr=0.001)
Loss:       MSELoss (on last pred_len timesteps)
LR Schedule: type1 — lr *= 0.5 per epoch
Early Stop: patience=5 on validation loss
AMP:        use_amp=True (FP16 mixed precision)
Epochs:     max 15
```

### 訓練流程

```
For epoch in range(15):
  1. Train:
     for batch in train_loader:
       → forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)
       → loss = MSE(output[:, -pred_len:, :], batch_y[:, -pred_len:, :])
       → scaler.scale(loss).backward()
       → optimizer.step()

  2. Validate:
     → avg_loss on val set (no grad)

  3. Early Stopping:
     → if val_loss improved: save checkpoint
     → elif patience exhausted: break

  4. LR Adjustment:
     → lr *= 0.5
```

### 各實驗收斂速度 (ETTh1 為例)

```
ETTh1_96:  Train 0.508→0.363 (12 epochs, early stop at 12)
ETTh1_192: Train 0.538→0.367 (15 epochs, no early stop)
ETTh1_336: Train 0.472→0.386 ( 6 epochs, early stop at 6)
ETTh1_720: Train 0.454→0.374 ( 7 epochs, early stop at 7)
```

### 潛在優化點

- LR schedule `type1` (每 epoch 減半) 過於激進，第 10 epoch 時 lr = 0.001 * 0.5^10 ~ 1e-6
- 沒有 warmup，第一個 epoch 用全 lr 開始
- 只用 MSE loss，沒有輔助 loss (e.g., frequency domain loss, contrastive loss)
- dec_inp 只是 zero padding + label_len，沒有 teacher forcing 變化
- batch_size=32 對大資料集可能太小 (Weather: 1147 steps/epoch)

---

## 10. 已完成實驗結果

### 10.1 Long-term Forecast (1.0p, Full Data) — 完成 24/28

#### ETTh1 (periodicity=24, 7 vars)

| pred_len | d_model | use_mem_gate | Epochs | 復現 MSE | 論文 MSE | 復現 MAE | 論文 MAE | MSE Gap |
|----------|---------|-------------|--------|---------|---------|---------|---------|---------|
| 96       | 32      | False       | 12     | 0.3638  | 0.361   | 0.3929  | 0.386   | +0.8%   |
| 192      | 32      | False       | 15     | 0.3968  | 0.397   | 0.4134  | 0.415   | -0.1%   |
| 336      | 64      | True        | 6      | 0.4210  | 0.420   | 0.4364  | 0.430   | +0.2%   |
| 720      | 256     | True        | 7      | 0.4589  | 0.443   | 0.4843  | 0.449   | **+3.6%** |
| **Avg**  |         |             |        | **0.410** | **0.405** | **0.432** | **0.420** | **+1.2%** |

#### ETTh2 (periodicity=24, 7 vars)

| pred_len | d_model | use_mem_gate | Epochs | MSE    | MAE    |
|----------|---------|-------------|--------|--------|--------|
| 96       | 64      | False       | 15     | 0.2667 | 0.3358 |
| 192      | 64      | False       | 14     | 0.3247 | 0.3745 |
| 336      | 128     | False       | 13     | 0.3508 | 0.3986 |
| 720      | 32      | False       | 8      | 0.4030 | 0.4460 |
| **Avg**  |         |             |        | **0.336** | **0.389** |

#### ETTm1 (periodicity=96, 7 vars)

| pred_len | d_model | use_mem_gate | Epochs | MSE    | MAE    |
|----------|---------|-------------|--------|--------|--------|
| 96       | 64      | True        | 13     | 0.2903 | 0.3466 |
| 192      | 32      | True        | 15     | 0.3295 | 0.3721 |
| 336      | 128     | True        | 8      | 0.3597 | 0.3922 |
| 720      | 32      | True        | 11     | 0.4221 | 0.4279 |
| **Avg**  |         |             |        | **0.350** | **0.385** |

#### ETTm2 (periodicity=96, 7 vars)

| pred_len | d_model | use_mem_gate | Epochs | MSE    | MAE    |
|----------|---------|-------------|--------|--------|--------|
| 96       | 32      | True        | 12     | 0.1710 | 0.2610 |
| 192      | 32      | True        | 9      | 0.2215 | 0.2966 |
| 336      | 32      | True        | 7      | 0.2816 | 0.3377 |
| 720      | 32      | True        | 9      | 0.3560 | 0.3844 |
| **Avg**  |         |             |        | **0.258** | **0.320** |

#### Electricity (periodicity=24, 321 vars)

| pred_len | d_model | use_mem_gate | Epochs | MSE    | MAE    |
|----------|---------|-------------|--------|--------|--------|
| 96       | 128     | True        | 15     | 0.1393 | 0.2414 |
| 192      | 128     | True        | 15     | 0.1542 | 0.2545 |
| 336      | 256     | True        | 15     | 0.1706 | 0.2706 |
| 720      | 64      | True        | 15     | 0.2090 | 0.3016 |
| **Avg**  |         |             |        | **0.168** | **0.267** |

#### Weather (periodicity=144, 21 vars)

| pred_len | d_model | use_mem_gate | Epochs | MSE    | MAE    |
|----------|---------|-------------|--------|--------|--------|
| 96       | 64      | True        | 10     | 0.1506 | 0.2017 |
| 192      | 64      | True        | 7      | 0.1958 | 0.2433 |
| 336      | 128     | True        | 8      | 0.2473 | 0.2875 |
| 720      | 64      | True        | 10     | 0.3166 | 0.3321 |
| **Avg**  |         |             |        | **0.228** | **0.266** |

#### Traffic (periodicity=24, 862 vars) — OOM 失敗

| pred_len | d_model | use_mem_gate | 可訓練參數 | 總參數 | 狀態 |
|----------|---------|-------------|-----------|--------|------|
| 96       | 128     | True        | 2.26M     | 153.5M | **CUDA OOM** |
| 192      | 128     | True        | 3.17M     | 154.4M | **CUDA OOM** |
| 336      | 256     | True        | 11.4M     | 162.7M | **CUDA OOM** |
| 720      | 512     | True        | 47.0M     | 198.3M | **CUDA OOM** |

**OOM 原因分析:**
- 瓶頸在 `_compute_global_memory()` 的 self-attention: `memory_attention(patches, patches, patches)`
- patches 形狀: `[B*862, 65, d_model]` → batch 維度 = 32*862 = 27,584
- 嘗試分配 862 MiB，GPU 剩餘不足
- 建議：減小 batch_size (16 或 8)，或對 n_vars 做分組處理 (channel-independent)

---

### 10.2 Few-shot Forecast (0.1p, 10% Data) — 進行中

#### ETTh1 (10% data)

| pred_len | d_model | Epochs | MSE    | MAE    |
|----------|---------|--------|--------|--------|
| 96       | 64      | 15     | 0.3896 | 0.4153 |
| 192      | 64      | 15     | 0.4109 | 0.4290 |
| 336      | 64      | 15     | 0.4283 | 0.4436 |
| 720      | 64      | 15     | 0.4590 | 0.4769 |
| **Avg**  |         |        | **0.422** | **0.441** |

#### ETTh2 (10% data)

| pred_len | d_model | Epochs | MSE    | MAE    |
|----------|---------|--------|--------|--------|
| 96       | 64      | 13     | 0.2861 | 0.3489 |
| 192      | 128     | 9      | 0.3443 | 0.3866 |
| 336      | 256     | 15     | 0.3755 | 0.4136 |
| 720      | 512     | 11     | 0.4232 | 0.4553 |
| **Avg**  |         |        | **0.357** | **0.401** |

#### ETTm1 (10% data)

| pred_len | d_model | Epochs | MSE    | MAE    |
|----------|---------|--------|--------|--------|
| 96       | 64      | 10     | 0.3019 | 0.3544 |
| 192      | 128     | 9      | 0.3346 | 0.3710 |
| 336      | 256     | 11     | 0.3698 | 0.3924 |
| 720      | 256     | 13     | 0.4205 | 0.4218 |
| **Avg**  |         |        | **0.357** | **0.385** |

#### ETTm2 (10% data)

| pred_len | d_model | Epochs | MSE    | MAE    |
|----------|---------|--------|--------|--------|
| 96       | 64      | 11     | 0.1685 | 0.2594 |
| 192      | 128     | 11     | 0.2239 | 0.2970 |
| 336      | 256     | 10     | 0.2706 | 0.3302 |
| 720      | 256     | 9      | 0.3536 | 0.3846 |
| **Avg**  |         |        | **0.254** | **0.318** |

#### Electricity (10% data)

| pred_len | d_model | Epochs | MSE    | MAE    |
|----------|---------|--------|--------|--------|
| 96       | 32      | 15     | 0.1684 | 0.2770 |
| 192      | 32      | 15     | 0.1809 | 0.2873 |
| 336      | 64      | 15     | 0.1987 | 0.3035 |
| 720      | 64      | 15     | 0.2372 | 0.3318 |
| **Avg**  |         |        | **0.196** | **0.300** |

#### Traffic (10% data) — 進行中

#### Weather (10% data) — 待跑

---

### 10.3 Full Data vs Few-shot 對比

| 資料集 | Full MSE (Avg) | 10% MSE (Avg) | 退化幅度 |
|--------|---------------|--------------|---------|
| ETTh1  | 0.410         | 0.422        | +2.9%   |
| ETTh2  | 0.336         | 0.357        | +6.3%   |
| ETTm1  | 0.350         | 0.357        | +2.0%   |
| ETTm2  | 0.258         | 0.254        | **-1.6%** (10%更好) |
| Electricity | 0.168     | 0.196        | +16.7%  |

**觀察：**
- ETT 系列在 10% 資料下退化非常小 (2-6%)，顯示模型泛化能力不錯
- ETTm2 在 10% 下反而略好，可能 full data 存在過擬合
- Electricity 退化最大 (+16.7%)，高維資料對資料量更敏感

---

### 10.4 Short-term Forecast — 待跑

待執行 `TimeVLM_short.sh` (M4 數據集, 6 個配置)

### 10.5 Zero-shot Transfer — 待跑

待執行 `TimeVLM_transfer.sh` (ETT 跨數據集遷移, 32 個配置)

---

## 11. 訓練時間統計

### 每 Epoch 實測耗時

| 資料集 | 變數 | Steps/epoch | 秒/epoch | 典型 Epochs | 單配置總時間 |
|--------|------|-------------|----------|------------|-------------|
| ETTh1/h2 (1.0p) | 7  | 252    | ~18s     | 6-15       | 2-5 min     |
| ETTm1/m2 (1.0p) | 7  | 1,075  | ~74s     | 7-15       | 9-19 min    |
| Weather (1.0p)   | 21 | 1,147  | ~81s     | 7-10       | 10-14 min   |
| Electricity (1.0p) | 321 | 557 | ~103s (d128), ~147s (d256) | 15 | 26-37 min |
| Traffic (1.0p)   | 862 | 378   | **OOM**  | —          | **失敗**    |
| ETTh (0.1p)      | 7  | ~25    | ~2.6s    | 9-15       | 0.4-0.7 min |
| ETTm (0.1p)      | 7  | ~107   | ~8.3s    | 9-15       | 1.2-2.1 min |
| Electricity (0.1p) | 321 | ~56 | ~8-11s   | 15         | 2-2.8 min   |

### 1.0p Script 實際總耗時

```
開始: 2026-04-01 10:44:43
結束: 2026-04-01 18:06:55
總耗時: 7 小時 22 分鐘 (含 Traffic 4次 OOM crash)
```

### 時間分解 (ETTh1_96 單步 ~0.07s)

```
估計各 stage 佔比 (基於 profiling 推測):
├── Data Loading + Transfer:     ~10%  (~0.007s)
├── Normalize + Patch Embed:     ~5%   (~0.004s)
├── Memory Bank (retrieve+update): ~5% (~0.004s)
├── Image Generation (Learnable): ~10% (~0.007s)
├── Text Generation:              ~2%  (~0.001s)
├── CLIP Forward Pass:            ~45% (~0.032s)  ← 主要瓶頸
├── Cross-Attention + Fusion:     ~8%  (~0.006s)
├── Loss + Backward:              ~15% (~0.011s)
└── Total:                        ~100% (~0.07s)
```

**CLIP 的 forward pass 佔約 45% 的計算時間，是最大瓶頸。**

### Electricity d_model 對訓練時間影響

| d_model | 秒/epoch | 可訓練參數 |
|---------|----------|-----------|
| 64      | ~91s     | 5.5M      |
| 128     | ~103s    | 2.3M-3.2M |
| 256     | ~147s    | 11.4M     |

d_model=256 比 128 慢 43%，主要因為 memory_attention self-attention 和 memory_head 的參數暴增。

---

## 12. 可優化方向摘要

### 嚴重問題

| 問題 | Stage | 影響 | 建議方向 |
|------|-------|------|---------|
| **Traffic OOM** | 3 (Memory) + 7 (Fusion) | 無法跑 862 vars | 減 batch_size / channel grouping / gradient checkpointing |
| **CLIP 45% 時間** | 6 (VLM) | 訓練效率低 | 預計算 CLIP embeddings 快取到磁碟 |
| **CLIP domain gap** | 6 (VLM) | 自然圖片 vs 時序圖片 | LoRA 微調 / 換 time-series 預訓練 encoder |

### 高優先級

| 問題 | Stage | 影響 | 建議方向 |
|------|-------|------|---------|
| 56→224 二次插值 + uint8 | 4 (Image) | 資訊損失 | 直接生成 224x224 / 保留 float |
| 77 token 限制 | 5 (Text) | 有效資訊極少 | 精簡 prompt / 換 BLIP2 (1024 tokens) |
| 1024→32 壓縮 | 7 (Fusion) | 資訊瓶頸 | 漸進壓縮 (1024→256→d_model) |
| ETTh1_720 Gap +3.6% | 全局 | 長 horizon 復現差距 | d_model=256 可能不夠，嘗試 512 |

### 中優先級

| 問題 | Stage | 影響 | 建議方向 |
|------|-------|------|---------|
| LR 衰減太快 | 8 (Training) | 後期 lr 太小 | cosine schedule + warmup |
| 只有 MSE loss | 8 (Training) | 單一優化目標 | 加 frequency domain loss |
| memory 不參與梯度 | 3 (Memory) | 記憶品質有上限 | 嘗試可微分更新 |
| residual skip 稀釋 multimodal | 7 (Fusion) | VLM 貢獻被削弱 | 調整 residual 權重 |
| Electricity 15 epochs 無 early stop | 8 (Training) | 可能訓練不足 | 增加 epochs 或調 patience |

### 低優先級

| 問題 | Stage | 影響 | 建議方向 |
|------|-------|------|---------|
| num_workers=32 | 1 (Data) | CPU 浪費 | 調至 4-8 |
| 固定 patch_len/stride | 2 (Patch) | 粒度單一 | multi-scale patching |
| ETTm2 10% 比 full 好 | 全局 | 可能過擬合 | 加 regularization / 減 epochs |
| L2 normalize in cross-attn | 7 (Fusion) | 限制表達力 | 嘗試移除 |

---

## 附錄 A: 模型參數分佈

```
┌─────────────────────────────────────────────────┐
│ CLIP (Frozen):  151,277,313  (76-99.8%)         │
│ ████████████████████████████████████████████████ │
│                                                  │
│ Trainable:      360K ~ 47M  (0.2-24%)          │
│ ██████████                                       │
│  ├── PatchEmbedding:    544 ~ 8,704             │
│  ├── memory_head:       200K ~ 24M   ← 最大    │
│  ├── temporal_head:     4K ~ 132K               │
│  ├── multimodal_enhancement: 66K ~ 263K         │
│  ├── cross_attention:   4K ~ 1M                 │
│  ├── prediction_gate:   193 ~ 1,442             │
│  ├── fusion_layer:      18K ~ 519K              │
│  ├── memory MLP:        8K ~ 525K               │
│  └── learnable_image:   ~33K (fixed)            │
└─────────────────────────────────────────────────┘
```

## 附錄 B: Traffic OOM 詳細錯誤

```
torch.cuda.OutOfMemoryError: CUDA out of memory.
  Tried to allocate 862.00 MiB.
  GPU 0 has a total capacity of 15.57 GiB of which 612.25 MiB is free.
  14.86 GiB in use, 13.80 GiB allocated by PyTorch, 772.68 MiB reserved but unallocated.

觸發位置:
  model.py → _compute_local_memory() → gate_weights[:,:,0:1] * local_memory  (pred=96)
  model.py → _compute_global_memory() → memory_attention()                    (pred=336, 720)

根因: patches shape = [B*862, 65, d_model]
  → B=32 時 batch 維度 = 27,584
  → self-attention 需要 O(n^2) 記憶體
```
