"""
Confusion matrices on the identity-disjoint TEST set for the ResNet ensemble (V8 + V4) and YOLO.
Two panels per model: fixed 0.5 cutoff, and the cutoff picked on VAL (max real recall s.t. fake recall >= 0.90).
Usage: python3 src/confusion_matrices.py --yolo_tag yolo11n_10ep_224
"""

import argparse
import os
import sys
sys.path.append("src")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

from dataset import CelebDFDataset, build_eval_transform, REAL_LABEL
from models_v2 import DeepFakeResNet50Enhanced

parser = argparse.ArgumentParser()
parser.add_argument("--yolo_tag", default="yolo11n_10ep_224")
args = parser.parse_args()

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DATA = "data/celebdf_faces_identity"
GENERAL_CKPT = "checkpoints/general_v8_identity.pt"
SPECIALIST_CKPT = "checkpoints/specialist_v4_identity.pt"
MAIN_W, SPEC_W = 0.6, 0.4
MIN_FAKE_RECALL = 0.90
THRESHOLDS = np.concatenate([np.logspace(-4, -2, 9), np.linspace(0.01, 0.99, 99)])
eval_t = build_eval_transform()


def load(path):
    m = DeepFakeResNet50Enhanced(num_classes=2, pretrained=False, freeze_early_layers=False)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()


general, specialist = load(GENERAL_CKPT), load(SPECIALIST_CKPT)


@torch.no_grad()
def resnet_ensemble_probs(split):
    ds = CelebDFDataset(f"{DATA}/{split}", eval_t, eval_t)
    labs, probs = [], []
    for images, y in DataLoader(ds, batch_size=8, shuffle=False):
        images = images.to(device)
        logits = MAIN_W * general(images) + SPEC_W * specialist(images)
        probs.extend(F.softmax(logits, dim=1)[:, REAL_LABEL].cpu().tolist())
        labs.extend(y.tolist())
    return np.array(labs), np.array(probs)


def yolo_labels(split):
    labs = []
    for cls, lab in [("real", 1), ("fake", 0)]:
        folder = os.path.join(DATA, split, cls)
        labs += [lab for f in sorted(os.listdir(folder)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return np.array(labs)


def rates(y, p, t):
    pred = p >= t
    return pred[y == 1].mean(), (~pred[y == 0]).mean()


def sweep(y, p):
    best_t, best_rr = None, -1.0
    for t in THRESHOLDS:
        rr, fr = rates(y, p, t)
        if fr >= MIN_FAKE_RECALL and rr > best_rr:
            best_t, best_rr = t, rr
    if best_t is None:
        best_t = max(THRESHOLDS, key=lambda t: sum(rates(y, p, t)))
    return best_t


def draw(ax, y, p, t, title):
    cm = confusion_matrix(y, (p >= t).astype(int), labels=[0, 1])
    row = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({row[i, j]:.0%})", ha="center", va="center",
                    color="white" if row[i, j] > 0.5 else "black", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred fake", "pred real"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["true fake", "true real"])
    ax.set_title(title, fontsize=10)
    return cm


rv_y, rv_p = resnet_ensemble_probs("val")
rt_y, rt_p = resnet_ensemble_probs("test")
yv_p = np.load(f"checkpoints/{args.yolo_tag}_val_probs.npy")
yt_p = np.load(f"checkpoints/{args.yolo_tag}_test_probs.npy")
yv_y, yt_y = yolo_labels("val"), yolo_labels("test")
assert len(yv_y) == len(yv_p) and len(yt_y) == len(yt_p), "YOLO label/probability length mismatch"

models = [("ResNet ensemble (V8 + V4)", rv_y, rv_p, rt_y, rt_p),
          (f"YOLO11n ({args.yolo_tag})", yv_y, yv_p, yt_y, yt_p)]

os.makedirs("figures", exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(9, 8))
for r, (name, vy, vp, ty, tp) in enumerate(models):
    t = sweep(vy, vp)  # picked on VAL only
    for c, (thr, tag) in enumerate([(0.5, "cutoff 0.50"), (t, f"cutoff {t:.3f} (picked on val)")]):
        cm = draw(axes[r, c], ty, tp, thr, f"{name}\n{tag}")
        tn, fp, fn, tpos = cm.ravel()
        print(f"{name} @ {thr:.3f}: real caught {tpos}/{tpos + fn} | fake flagged as real {fp}/{fp + tn}")
fig.suptitle("Identity-disjoint TEST set (13 unseen people); cell % = share of that true class", fontsize=11)
fig.tight_layout()
fig.savefig("figures/confusion_matrices.png", dpi=140)
print("saved figures/confusion_matrices.png")