# Wafer-Map Defect Classification (WM-811K)

A reproduction **and comparative study** of efficient deep-learning models for semiconductor
wafer-map defect classification, built on the **WM-811K** dataset (172,950 labeled wafers,
9 defect classes, ~85% class imbalance).

Baseline reproduced from:
> Eunmi Shin & Chang D. Yoo, *Efficient Convolutional Neural Networks for Semiconductor
> Wafer Bin Map Classification*, **Sensors 2023, 23, 1926** ([s23041926](https://doi.org/10.3390/s23041926)).

> **TL;DR** — Reproduced published lightweight-CNN results (~98% accuracy) and ran a
> controlled study across 6+ architectures, two losses, and from-scratch vs. ImageNet
> pretraining. The key finding: **model capacity is not the accuracy ceiling — rare-class
> data scarcity is.** Full write-up in [`docs/REPORT.md`](docs/REPORT.md); pipeline details
> in [`docs/TECHNICAL.md`](docs/TECHNICAL.md).

---

## The task

Single-label classification of 9 wafer-bin-map patterns:
`Center · Donut · Edge-Loc · Edge-Ring · Loc · Near-full · Random · Scratch · none`.

The dataset is **severely imbalanced** — 85% is `none` (defect-free), and `Near-full` is
0.09% — so **macro-F1**, not accuracy, is the headline metric (a model that predicts `none`
for everything still scores ~85–98% accuracy while being useless).

## Results (test set, macro-F1)

| Model | Loss | Init | Test Acc | **Macro-F1** |
|---|---|---|---|---|
| ResNet18 | cross-entropy | scratch | 0.957 | 0.841 |
| MobileNetV3-Small | cross-entropy | scratch | 0.953 | 0.805 |
| EfficientNetV2-S | class-balanced focal | ImageNet | 0.961 | 0.845 |
| ConvNeXt-V2-Nano | class-balanced focal | ImageNet | ~0.96 | ~0.847 |
| *Paper (MobileNetV3, full 4-fold)* | *cross-entropy* | *scratch* | *0.980* | *0.895* |

> These are **single-fold, fast-config** numbers (see [`docs/REPORT.md`](docs/REPORT.md)
> for the exact protocol and honest caveats). Swapping to bigger/modern backbones moved
> macro-F1 by <1 point — the empirical basis for the study's main finding.

## Quickstart (Google Colab — recommended)

The dataset is ~2 GB uncompressed, so training runs on Colab (GPU), not a laptop.

1. Open **[`notebooks/wafer_colab_allinone.ipynb`](notebooks/wafer_colab_allinone.ipynb)** in Colab.
2. `Runtime → Change runtime type → GPU`.
3. **Run all.** The notebook pulls the dataset from Drive, converts it once, trains, and
   reports accuracy / macro-F1 / per-class F1 / confusion matrices / efficiency.

It is fully **self-contained** (no repo clone needed), **Drive-persistent** (cache +
checkpoints + results saved to Drive), and **crash-safe / resumable** (checkpoints every
epoch, mid-model resume after a disconnect).

### Or as a Python package (CUDA box)

```bash
pip install -r requirements.txt
python run_repro.py --config configs/repro.yaml --out runs/repro
python run_repro.py --profile-only          # just the params/FLOPs/throughput tables
```

## Repository layout

```
notebooks/
  wafer_colab_allinone.ipynb   ← primary, self-contained Colab notebook
  colab_run.ipynb              ← earlier step-by-step variant
src/
  data/preprocess.py   LSWMD.pkl → filtered labeled NumPy cache; {0,1,2} map → 224×224×3
  data/dataset.py      torch Dataset + augmentation pipeline
  data/splits.py       stratified 80/20 + k-fold + class oversampling
  models/registry.py   backbones (torchvision + timm), heads re-targeted to 9 classes
  engine/train.py      training loop, k-fold CV, early stopping
  engine/evaluate.py   accuracy, macro-F1, per-class P/R/F1, confusion matrices
  engine/profile.py    params, FLOPs/MAdds, GPU+CPU throughput
configs/repro.yaml     all hyperparameters, annotated against the paper
scripts/inspect_data.py  stream-inspect the raw pickle (schema probe)
run_repro.py           end-to-end CLI driver
docs/
  REPORT.md            full project report (problem → method → results → analysis)
  TECHNICAL.md         architecture, data pipeline, reproducibility, design decisions
```

## Documentation

- **[Project Report](docs/REPORT.md)** — problem, dataset, method, results, analysis, related work, future work.
- **[Technical Documentation](docs/TECHNICAL.md)** — code architecture, data pipeline, the legacy-pickle engineering fix, reproducibility.

## Key engineering highlight

`LSWMD.pkl` was pickled by an ancient pandas and stores `Int64Index`, a class **removed in
pandas 2.0** — so modern environments (including Colab) cannot read it at all. Solved by a
one-time read in an isolated pandas-1.5.3 environment, converting to a **version-independent
NumPy cache** that the rest of the pipeline consumes. Details in [`docs/TECHNICAL.md`](docs/TECHNICAL.md).

## License / data

Code released for educational/portfolio use. The WM-811K dataset is **not** included
(download separately; `data/` is git-ignored).
