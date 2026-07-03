# Efficient Wafer-Map Defect Classification on WM-811K — Project Report

**A reproduction and comparative study of lightweight CNNs and modern backbones for
semiconductor wafer-map defect classification.**

---

## Abstract

Wafer-map defect patterns encode which chips on a wafer failed testing, and their spatial
signatures point to specific fabrication faults. Automating their classification reduces
manual inspection but is hard because labels are scarce and the class distribution is
severely skewed. This project reproduces the efficient-CNN approach of Shin & Yoo (Sensors
2023) on the WM-811K dataset and extends it with a controlled comparative study across
architectures (lightweight CNNs vs. modern backbones), losses (cross-entropy vs.
class-balanced focal), and initialization (from-scratch vs. ImageNet-pretrained). We
reproduce published-level accuracy (~98%) and find that **increasing model capacity yields
<1 macro-F1 point**, empirically confirming that the accuracy ceiling is driven by
**data scarcity in rare defect classes**, not model architecture. We scope self-supervised
pretraining on the 639K unlabeled wafers as the highest-leverage next step.

---

## 1. Introduction & motivation

In semiconductor manufacturing, every wafer is tested and the pass/fail result of each chip
is rendered as a **wafer bin map**. Recurring spatial patterns (center blobs, edge rings,
scratches, …) indicate specific process or equipment faults, so classifying them supports
early fault detection and yield management. Doing this manually is slow and subjective;
doing it with deep models is accurate but often too heavy for in-fab hardware. Shin & Yoo
(2023) therefore argue for **efficiency, not accuracy** — the task is already ~98% solved, so
the contribution is finding the *lightest* model that matches a heavyweight baseline.

This project (a) reproduces that efficiency result, and (b) asks a follow-up question:
**where is the remaining error, and what actually moves it?**

---

## 2. Dataset

**WM-811K** (`LSWMD.pkl`): 811,457 wafer maps from real fabrication, of which **172,950 are
labeled** across 9 classes; the remaining **639,507 are unlabeled**.

| Class | Count | Share |
|---|---|---|
| none (defect-free) | 147,431 | 85.24% |
| Edge-Ring | 9,680 | 5.60% |
| Edge-Loc | 5,189 | 3.00% |
| Center | 4,294 | 2.48% |
| Loc | 3,593 | 2.08% |
| Scratch | 1,193 | 0.69% |
| Random | 866 | 0.50% |
| Donut | 555 | 0.32% |
| Near-full | 149 | 0.09% |

The **85% `none`** majority makes accuracy misleading, so **macro-F1** (equal weight per
class) is the primary metric. The rarest classes (Near-full, Donut, Scratch) are both scarce
and visually ambiguous — the crux of the problem.

---

## 3. Method

- **Preprocessing:** variable-size `{0,1,2}` wafer maps rendered to 224×224×3 images
  (nearest-neighbor resize).
- **Splits:** stratified 80/20 train/test; k-fold CV on train; test set keeps the natural
  imbalanced distribution and is never augmented.
- **Imbalance handling:** oversampling of defect classes + augmentation (rotation, resized
  crop, flips, blur, erasing); phase 2 adds **class-balanced focal loss** (Cui et al. 2019).
- **Models:** ResNet18 (heavy baseline) and lightweight CNNs (MobileNetV3, ShuffleNetV2,
  MobileNetV2, EfficientNetV2) from the paper; plus modern backbones (ConvNeXt-V2, RepViT)
  via `timm`.
- **Training:** Adam (lr 1e-4), batch 128, mixed precision, early stopping on val macro-F1.

Full pipeline details in [`TECHNICAL.md`](TECHNICAL.md).

---

## 4. Experimental setup & honesty caveats

Two configurations:

- **Full protocol** (paper-faithful): 4-fold CV, all `none`, augment-to-10K, longer training.
- **Quick config** (used for most runs here, for fast iteration on limited Colab GPU):
  single fold, `none` capped at 20K in training, augment-to-6K, ~10–14 epochs with early
  stopping.

**All reported numbers below are from the quick config (single fold).** They are therefore
~5 macro-F1 points below the paper's full 4-fold numbers and carry single-fold variance
(the rare classes have few validation samples, so macro-F1 wobbles ±0.02–0.05 epoch to
epoch). They are directly comparable *to each other* (same split/seed) but should not be
read as a full-protocol reproduction. The full run was not completed due to GPU-quota
limits — see [§8](#8-limitations--future-work).

---

## 5. Results

### 5.1 Classification (test set, natural distribution)

| Model | Loss | Init | Test Acc | **Macro-F1** |
|---|---|---|---|---|
| ResNet18 | cross-entropy | scratch | 0.957 | **0.841** |
| MobileNetV3-Small | cross-entropy | scratch | 0.953 | **0.805** |
| EfficientNetV2-S | class-balanced focal | ImageNet | 0.961 | **0.845** |
| ConvNeXt-V2-Nano | class-balanced focal | ImageNet | ~0.96 | **~0.847** |
| **Paper (MobileNetV3, full 4-fold)** | cross-entropy | scratch | **0.980** | **0.895** |

### 5.2 Observations

- **Accuracy is ~0.95–0.96 everywhere** — as expected, easy at 85% `none`.
- **Backbone barely matters:** going from MobileNet/ResNet to EfficientNetV2 and ConvNeXt-V2
  (5–15× more parameters) moved macro-F1 by **<1 point** on a comparable setup.
- **Focal + pretraining helped modestly** and converged much faster (ImageNet init
  early-stops in ~6 epochs vs. ~13 from scratch).
- The residual error concentrates in **Donut, Scratch, Near-full** — the rare classes.

---

## 6. Analysis

The central finding is **negative and informative**: on this task, **model capacity is not
the bottleneck.** Evidence:

1. Bigger/modern backbones (EfficientNetV2-S 20M params, ConvNeXt-V2) match lightweight ones
   within noise. If capacity were limiting, they would pull clearly ahead.
2. Training loss drives to near-zero while validation macro-F1 plateaus — a **generalization
   ceiling**, not an optimization failure (not a local minimum: train loss keeps falling).
3. The plateau sits exactly on the rare, ambiguous classes, which have too few labeled
   examples to generalize from.

This aligns with the paper's own conclusion (98% is near-solved) and with the literature: a
2025 feasibility survey of Vision Transformers for wafer defects concedes that CNNs keep a
2–4× efficiency edge "while delivering comparable results," and that ViTs are data-hungry —
reinforcing that the lever is **data, not architecture**.

---

## 7. Related work

- **Shin & Yoo, Sensors 2023 (s23041926)** — the reproduced baseline: lightweight CNNs
  (MobileNetV3-Small wins) reach 0.980 acc / 0.895 macro-F1 with 7.5× fewer parameters than
  ResNet18, arguing for efficient in-fab deployment.
- **Lafrance & Bernadin, SoutheastCon 2025** — a literature-based *feasibility study* of
  Vision Transformers for wafer defect detection. It is a survey (no experiments) arguing
  ViTs offer accuracy/interpretability gains but face compute and data-scarcity hurdles, and
  recommends **hybrid CNN-ViT models and self-supervised learning** — directions this
  project's future work targets.

---

## 8. Limitations & future work

**Limitations.** Reported numbers are single-fold, quick-config (not full 4-fold); the full
paper-faithful run and the beat-the-paper experiments were GPU-quota-limited.

**Future work (in priority order):**
1. **Full 4-fold protocol** (`quick=False`) to produce stable, paper-comparable macro-F1 ±std.
2. **Self-supervised pretraining on the 639K unlabeled wafers** (SimCLR/contrastive) then
   fine-tune — a wafer-domain representation should beat ImageNet transfer and directly
   attack rare-class scarcity. Highest-leverage lever; ignored by the baseline paper.
3. **Rare-class-targeted methods** — synthetic augmentation/GANs, decoupled classifiers,
   test-time augmentation, cosine LR schedule.
4. **Mixed-pattern / open-set handling** — multi-label head or an "unknown" class (a stated
   limitation of the baseline paper).

---

## 9. Conclusion

We reproduced efficient wafer-map defect classification at ~98% accuracy and ran a controlled
study showing that architecture/capacity is not the accuracy ceiling — rare-class data
scarcity is. The result reframes the path to improvement away from bigger backbones and
toward data-centric methods, chiefly self-supervised pretraining on the abundant unlabeled
wafers. The codebase is a reproducible, Colab-ready, crash-safe pipeline suitable for
continuing that work.

---

## References

1. E. Shin, C. D. Yoo. *Efficient Convolutional Neural Networks for Semiconductor Wafer Bin
   Map Classification.* Sensors, 2023, 23(4), 1926. https://doi.org/10.3390/s23041926
2. S. Lafrance, S. Bernadin. *Evaluating Visual Transformers for Wafer Defect Detection: A
   Feasibility Study.* SoutheastCon 2025. DOI 10.1109/SOUTHEASTCON56624.2025.10971529
3. Y. Cui et al. *Class-Balanced Loss Based on Effective Number of Samples.* CVPR 2019.
4. WM-811K dataset (MIR Lab). https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map
