"""
Single-ResNet evaluation, same protocol as evaluate_yolo_identity.py.
Usage: python3 src/evaluate_resnet_identity.py --ckpt checkpoints/resnet_adamw.pt
"""

import argparse
import os
import re
import sys
sys.path.append("src")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from dataset import CelebDFDataset, build_eval_transform, REAL_LABEL
from models_v2 import DeepFakeResNet50Enhanced

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
args = parser.parse_args()

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DATA = "data/celebdf_faces_identity"
MIN_FAKE_RECALL = 0.90
THRESHOLDS = np.concatenate([np.logspace(-4, -2, 9), np.linspace(0.01, 0.99, 99)])
N_BOOT = 2000
rng = np.random.default_rng(0)

model = DeepFakeResNet50Enhanced(num_classes=2, pretrained=False, freeze_early_layers=False)
model.load_state_dict(torch.load(args.ckpt, map_location=device))
model = model.to(device).eval()

eval_t = build_eval_transform()
val_ds = CelebDFDataset(f"{DATA}/val", eval_t, eval_t)
test_ds = CelebDFDataset(f"{DATA}/test", eval_t, eval_t)


@torch.no_grad()
def probs_for(ds):
    labs, probs = [], []
    for images, y in DataLoader(ds, batch_size=8, shuffle=False):
        p = F.softmax(model(images.to(device)), dim=1)[:, REAL_LABEL]
        labs.extend(y.tolist())
        probs.extend(p.cpu().tolist())
    return np.array(labs), np.array(probs)


def rates(y, p, t):
    pred = p >= t
    return pred[y == 1].mean(), (~pred[y == 0]).mean(), (pred & (y == 1)).sum() / max(pred.sum(), 1)


val_y, val_p = probs_for(val_ds)
test_y, test_p = probs_for(test_ds)

t, best_rr = None, -1.0
for th in THRESHOLDS:                       # threshold picked on VAL only
    rr, fr, _ = rates(val_y, val_p, th)
    if fr >= MIN_FAKE_RECALL and rr > best_rr:
        t, best_rr = th, rr
if t is None:
    t = max(THRESHOLDS, key=lambda th: sum(rates(val_y, val_p, th)[:2]))
pred = test_p >= t

clusters = np.array([re.findall(r"id\d+", os.path.basename(p))[0] for p, _ in test_ds.samples])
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
print(f"\ncheckpoint: {args.ckpt} | test people: {len(people)} | threshold (val): {t:.3f} | val AUC: {roc_auc_score(val_y, val_p):.3f}")
print(f"test real recall: {fmt(rr, rr_l)}")
print(f"test fake recall: {fmt(fr, fr_l)}")
print(f"test AUC:         {fmt(roc_auc_score(test_y, test_p), auc_l)}")
print(f"test precision:   {prec:.3f}")