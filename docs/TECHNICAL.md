# Technical Documentation

Architecture, data pipeline, key engineering decisions, and reproducibility notes for the
wafer-map defect classification project.

---

## 1. System overview

```
LSWMD.pkl (raw, 2 GB)
   │  [isolated pandas 1.5.3 env — one-time]
   ▼
maps.npy + labels.npy  (version-independent NumPy cache)
   │  [render {0,1,2} → 224×224×3, augment]
   ▼
torch Dataset ─► DataLoader ─► backbone (torchvision / timm) ─► 9-class head
   │                                                              │
   │                                          [Adam, AMP, focal/CE, early stop]
   ▼                                                              ▼
stratified k-fold CV                                    metrics: macro-F1, per-class,
                                                        confusion matrix, params/FLOPs
```

Two execution front-ends share the same logic:
- **`notebooks/wafer_colab_allinone.ipynb`** — self-contained, Drive-persistent, resumable (primary).
- **`src/` package + `run_repro.py`** — the same pipeline as importable modules for a CUDA box.

---

## 2. Data pipeline

### 2.1 The legacy-pickle problem (and fix)

`LSWMD.pkl` is a pandas DataFrame pickled with a **very old pandas (<0.20)**. It stores
`Int64Index` objects and references the `pandas.indexes` module — both **removed in pandas
2.0**. Consequently:

- Modern pandas (Colab ships 2.x) raises `ModuleNotFoundError: pandas.indexes` /
  `Invalid Int64Index`. A shim can't help — the class no longer exists.

**Fix:** read the pickle exactly once inside an **isolated `pandas==1.5.3` / `numpy==1.24`
environment** (built with `uv`, walled off from the training env's NumPy), then persist a
**version-independent artifact**:

- `maps.npy` — object array of small `uint8` wafer maps (values `{0,1,2}`).
- `labels.npy` — `int8` class indices.
- `meta.json` — class names + per-class counts.

Everything downstream reads the `.npy` cache and never touches pandas again. On Colab this
runs as a subprocess so it never collides with the torch/NumPy ABI. See
`scripts/inspect_data.py` and the converter cell in the notebook.

### 2.2 Label normalization

`failureType` is stored as nested arrays (e.g. `[['Center']]`) and is empty for the 639K
unlabeled wafers. Labels are normalized (lowercased, de-spaced) and mapped to a canonical
9-class list (`Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch, none`),
handling spelling variants (`edge-loc`/`edgeloc`, `near-full`/`nearfull`, …).

### 2.3 Rendering

Wafer maps are variable-size 2-D arrays with values `{0: no die, 1: good die, 2: fail die}`.
Each is rendered lazily to a **224×224×3** image (default `gray` encoding: `{0,1,2}` →
`{0,128,255}` replicated across channels; nearest-neighbor resize to keep die boundaries
crisp). Rendering happens in the Dataset, not the cache — caching 172K rendered RGB images
would be ~26 GB; the small maps are only a few hundred MB.

### 2.4 Splits & imbalance handling

- **80/20** stratified train/test. Within train, **k-fold** stratified CV (paper uses 4).
- Test set keeps the **natural (imbalanced) distribution** — never augmented.
- **Oversampling:** defect classes are oversampled toward a target (e.g. 10K each); `none`
  is optionally capped for speed. Augmentation supplies the variety.
- **Augmentation (train only):** RandomRotation, RandomResizedCrop, H/V flips, GaussianBlur,
  RandomErasing (the paper's §3.1 set).

---

## 3. Models

`src/models/registry.py` / the notebook's `build_model`:

- **torchvision** backbones: `resnet18`, `efficientnet_v2_s`, `shufflenet_v2_x1_0/x0_5`,
  `mobilenet_v2`, `mobilenet_v3_small` — final classifier swapped to 9 classes.
- **timm** fallback for modern backbones: `convnextv2_nano.*`, `repvit_*`, `maxvit_tiny.*`,
  `mobilenetv4_*`, etc.
- `pretrained=True` loads ImageNet weights and auto-enables ImageNet input normalization.

---

## 4. Training & evaluation

- **Optimizer:** Adam, lr 1e-4 (paper), batch 128, mixed precision (AMP) on CUDA.
- **Loss:** cross-entropy (paper) **or** class-balanced **focal loss** (phase 2) — the
  class-balanced weights use the effective-number formulation (Cui et al. 2019).
- **Early stopping** on validation macro-F1; best weights restored.
- **Metrics:** accuracy, macro-F1 (headline), per-class precision/recall/F1, confusion
  matrices (raw + normalized).
- **Profiling:** parameter count, FLOPs/MAdds (via `fvcore`), GPU/CPU throughput.

### Crash-safety (notebook)

Training state (model + optimizer + scaler + best weights + history) is checkpointed to
**Google Drive every epoch**. On a disconnect, re-running **restores finished models and
resumes a half-trained model from its last epoch**. Results are written to Drive
`results.json` after each model.

---

## 5. Reproducibility

- Fixed seeds across NumPy / torch / split generation.
- All hyperparameters live in `configs/repro.yaml` (CLI) or the notebook `CFG` dict.
- The `.npy` cache makes runs independent of the local pandas/NumPy versions.
- Faithful-deviation log (where we differ from the paper, and why):
  - Channel encoding defaults to `gray` (paper only says "3-channel").
  - Epoch count unspecified in paper → 30 + early stopping.
  - AMP added for speed (CUDA only) — not in the paper.
  - "Quick" config (single fold, capped `none`, augment-to-6k) used for fast iteration;
    the full protocol is `quick=False`.

---

## 6. Repository map

| Path | Purpose |
|---|---|
| `notebooks/wafer_colab_allinone.ipynb` | primary self-contained Colab notebook |
| `src/data/preprocess.py` | pickle → labeled `.npy` cache; rendering |
| `src/data/dataset.py` | torch Dataset + transforms |
| `src/data/splits.py` | stratified split + k-fold + oversampling |
| `src/models/registry.py` | backbone construction (torchvision + timm) |
| `src/engine/{train,evaluate,profile}.py` | loop, metrics, resource profiling |
| `configs/repro.yaml` | annotated hyperparameters |
| `scripts/inspect_data.py` | stream schema probe of the raw pickle |
| `run_repro.py` | end-to-end CLI driver |
