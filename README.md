# Deepfake Detection under Class Imbalance

Detecting manipulated faces in **Celeb-DF v2** with ResNet-50 — and fixing the failure mode that
benchmark numbers hide: a model that reports **86.9% accuracy while missing 95.5% of the real
faces**.

Most deepfake classifiers are trained and evaluated on balanced data. Real footage is not
balanced. This repository studies what actually breaks when it isn't, and which interventions
recover the minority class.

---

## The problem in one table

The baseline ResNet-50 looks fine on accuracy and is useless in practice:

| Model | Accuracy | Real recall | Fake recall |
|---|---|---|---|
| ResNet-50 baseline | 86.9% | **4.5%** | 99.9% |
| V4 — weighted sampling + loss weighting | 88.2% | 18.0% | 99.3% |
| YOLOv11n baseline | 94.6% | 73.0% | 98.0% |
| **General + specialist ensemble, tuned threshold** | — | **82.0%** | **91.3%** |

The baseline predicts "fake" almost every time. With a 9:1 class ratio that still scores ~87%,
which is why accuracy is the wrong metric for this task.

Final ensemble test AUC: **0.938**, on 89 real test faces.

---

## What actually worked

Ranked by contribution, measured by ablation:

| Rank | Technique | Effect |
|---|---|---|
| 1 | **Face cropping + 10 real frames/video** | AUC 0.736 → **0.935** |
| 2 | **Validation-set threshold tuning** | +18% to +48% real recall |
| 3 | **General + specialist ensemble** | +8.0 to +11.1 pp real recall |
| 4 | **WeightedRandomSampler** (sampling alone, no loss weighting) | real recall 4.5% → 14.6% |
| 5 | Layer freezing, FC-head changes, loss re-weighting alone, SGD tweaks | ~no reliable gain |

The single largest win was **data**, not architecture: Haar face cropping and sampling more real
frames per video moved AUC by ~0.2 on its own.

---

## Pipeline

```
src/
├── preprocess.py                 # video → frames, train/val/test split
├── preprocess_faces.py           # Haar face detection + cropping
├── preprocess_identity.py        # identity-aware cropping
├── preprocess_multiframe.py      # multi-frame sampling per video
├── identity_split.py             # identity-disjoint split (no actor leakage)
├── dataset.py                    # torch Dataset, transforms, REAL=1 / FAKE=0
├── models.py                     # ResNet-50 with 2-class head
├── models_v2.py / models_efficientnet.py
│
├── train_resnet*.py              # baseline → v5 (weighted sampling, loss weights)
├── train_specialist*.py          # minority-class specialist models
├── train_general_v6*.py          # full fine-tune
├── train_general_v7_multi.py     # multi-frame
├── train_general_v8_identity.py  # final: checkpointed on val ROC-AUC
├── train_yolo*.py                # YOLOv11n classification baseline
│
├── evaluate_*.py                 # per-checkpoint metrics
├── evaluate_ensemble.py          # 0.6·general + 0.4·specialist, threshold sweep
├── compare_*.py                  # model-vs-model comparisons
├── gradcam_compare.py            # Grad-CAM, same images, ResNet vs YOLO
└── check_shortcut.py             # tests for shortcut / artifact leakage
```

**Evaluation protocol.** Every reported number is from the **held-out test split**. The decision
threshold is swept on **validation only** and then applied **once** to test. `check_overlap.py`,
`check_identity_disjoint.py` and `check_shortcut.py` guard against identity leakage and
dataset artifacts inflating results.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data (Celeb-DF v2, plus the YouTube-real set) is not included — download it separately and lay it
out as:

```
data/
├── celebdf_frames/{train,test}/{real,fake}/
├── celebdf_faces/{train,test}/{real,fake}/          # face-cropped
├── celebdf_faces_identity/{train,test}/{real,fake}/ # identity-disjoint
└── identity_split.json
```

## Run

```bash
# 1. extract frames
python src/preprocess.py

# 2. crop faces
python src/preprocess_faces.py

# 3. build an identity-disjoint split
python src/identity_split.py

# 4. train the general model
python src/train_general_v8_identity.py

# 5. ensemble + threshold sweep (final numbers)
python src/evaluate_ensemble.py
```

Trained weights live in `checkpoints/`; evaluation logs in `checkpoints/*_eval_report.txt`.

---

## Results

**Confusion matrices and per-version reports:** `checkpoints/*_eval_report.txt`.
**Grad-CAM comparison:** `figures/`, `heatmaps/` — includes confident-correct, false-alarm,
caught, and missed cases on the identity-disjoint test set.

Sampled per-version reports:

```
Baseline ResNet-50        accuracy 0.869   real recall 0.045   fake recall 0.999
V4 weighted sampling      accuracy 0.882   real recall 0.180   fake recall 0.993
YOLOv11n                  accuracy 0.946   real recall 0.730   fake recall 0.980
```

---

## Limitations (worth reading before citing these numbers)

- **Identity-disjoint real recall drops to 55.0%.** Frame-level benchmarks overestimate
  generalisation to unseen people. This is the most important caveat in the project.
- **89 real test faces.** Recall estimates have wide confidence intervals at that size.
- Face cropping depends on Haar cascades — it fails on profile or occluded faces.
- Thresholds are tuned per setup; they are not transferable across datasets.

## Next

Spatio-temporal modelling (video-level, not frame-level) to use temporal inconsistency as signal,
and a larger identity-disjoint evaluation set.

---

## References

- Y. Derisma and Silvana, "Balancing deepfake detection using weighted loss and sampling with
  R3D-18," *Proc. IEEE ICSECS*, pp. 102–108, 2025.
- Celeb-DF v2 — Li et al., *CVPR* 2020.

## Write-up

Three-part post covering the baseline failure, the method, and the test-set evaluation:
`deepfake-part1`, `deepfake-part2`, `deepfake-part3` on the author's site.
