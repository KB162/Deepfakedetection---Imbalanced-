"""
Same protocol as compare_identity.py, for one YOLO model.
Usage: python3 src/evaluate_yolo_identity.py --weights <best.pt> --imgsz 640 --tag yolo11n_10ep
"""

import argparse
import os
import re

import numpy as np
from sklearn.metrics import roc_auc_score
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--weights", required=True)
parser.add_argument("--imgsz", type=int, default=640)
parser.add_argument("--tag", default="yolo")
args = parser.parse_args()

DATA = "data/celebdf_faces_identity"
MIN_FAKE_RECALL = 0.90
THRESHOLDS = np.concatenate([np.logspace(-4, -2, 9), np.linspace(0.01, 0.99, 99)])
N_BOOT = 2000
rng = np.random.default_rng(0)

model = YOLO(args.weights)
print("class names:", model.names)
real_idx = [k for k, v in model.names.items() if v == "real"][0]


def list_split(split):
    paths, labels = [], []
    for cls, lab in [("real", 1), ("fake", 0)]:
        folder = os.path.join(DATA, split, cls)
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(folder, f))
                labels.append(lab)
    return paths, np.array(labels)


def real_probs(paths, chunk=8):
    out = []
    for i in range(0, len(paths), chunk):
        results = model.predict(paths[i:i + chunk], imgsz=args.imgsz, device="mps",
                                verbose=False, batch=chunk)
        out.extend(float(r.probs.data[real_idx]) for r in results)
    return np.array(out)
def rates(y, p, t):
    pred = p >= t
    rr = pred[y == 1].mean()
    fr = (~pred[y == 0]).mean()
    prec = (pred & (y == 1)).sum() / max(pred.sum(), 1)
    return rr, fr, prec


def pick_threshold(y, p):
    best_t, best_rr = None, -1.0
    for t in THRESHOLDS:
        rr, fr, _ = rates(y, p, t)
        if fr >= MIN_FAKE_RECALL and rr > best_rr:
            best_t, best_rr = t, rr
    if best_t is None:
        best_t = max(THRESHOLDS, key=lambda t: sum(rates(y, p, t)[:2]))
    return best_t


val_paths, val_y = list_split("val")
test_paths, test_y = list_split("test")
val_p, test_p = real_probs(val_paths), real_probs(test_paths)
np.save(f"checkpoints/{args.tag}_val_probs.npy", val_p)
np.save(f"checkpoints/{args.tag}_test_probs.npy", test_p)

t = pick_threshold(val_y, val_p)  # VAL only
pred = test_p >= t

# bootstrap over PEOPLE (first id in the filename; fakes involve two people, so this is approximate)
clusters = np.array([re.findall(r"id\d+", os.path.basename(p))[0] for p in test_paths])
people = np.unique(clusters)
members = {p: np.where(clusters == p)[0] for p in people}
rr_l, fr_l, auc_l = [], [], []
for _ in range(N_BOOT):
    idx = np.concatenate([members[p] for p in rng.choice(people, size=len(people), replace=True)])
    y = test_y[idx]
    if y.min() == y.max():
        continue
    rr_l.append(pred[idx][y == 1].mean())
    fr_l.append((~pred[idx][y == 0]).mean())
    auc_l.append(roc_auc_score(y, test_p[idx]))


def fmt(point, arr):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"


rr, fr, prec = rates(test_y, test_p, t)
print(f"\ntest people (clusters): {len(people)} | threshold picked on val: {t:.3f} | val AUC: {roc_auc_score(val_y, val_p):.3f}")
print(f"test real recall: {fmt(rr, rr_l)}")
print(f"test fake recall: {fmt(fr, fr_l)}")
print(f"test AUC:         {fmt(roc_auc_score(test_y, test_p), auc_l)}")
print(f"test precision:   {prec:.3f}")
print(f"(at cutoff 0.50: real recall {rates(test_y, test_p, 0.5)[0]:.3f}, fake recall {rates(test_y, test_p, 0.5)[1]:.3f})")