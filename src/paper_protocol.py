"""
Paper-protocol diagnostic. Shows what our models score when the threshold is chosen AND scored on
VALIDATION (paper-style, optimistic) next to val-picked / test-scored (honest).
Use same-split numbers only as a labeled diagnostic, never as a headline result.
"""

import os
import sys
sys.path.append("src")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

from dataset import CelebDFDataset, build_eval_transform, REAL_LABEL
from models_v2 import DeepFakeResNet50Enhanced

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MAIN_W, SPEC_W = 0.6, 0.4
MIN_FAKE_RECALL = 0.90
THRESHOLDS = np.concatenate([np.logspace(-4, -2, 9), np.linspace(0.01, 0.99, 99)])

# (label, data dir, general checkpoint, specialist checkpoint or None)
CONFIGS = [
    ("frames   V3 general",         "data/celebdf_frames",         "checkpoints/resnet50_v3_enhanced.pt", None),
    ("frames   V3+amp8 ensemble",   "data/celebdf_frames",         "checkpoints/resnet50_v3_enhanced.pt", "checkpoints/specialist_amp8.pt"),
    ("faces    V7 general",         "data/celebdf_faces_multi",    "checkpoints/general_v7_multi.pt",     None),
    ("faces    V7+V3spec ensemble", "data/celebdf_faces_multi",    "checkpoints/general_v7_multi.pt",     "checkpoints/specialist_v3_multi.pt"),
    ("identity V8 general",         "data/celebdf_faces_identity", "checkpoints/general_v8_identity.pt",  None),
    ("identity V8+V4 ensemble",     "data/celebdf_faces_identity", "checkpoints/general_v8_identity.pt",  "checkpoints/specialist_v4_identity.pt"),
]
# YOLO: reuses probabilities saved by evaluate_yolo_identity.py (tag = the --tag you used)
YOLO_RUNS = [("identity YOLO 640px", "yolo11n_10ep"), ("identity YOLO 224px", "yolo11n_10ep_224")]
YOLO_DATA = "data/celebdf_faces_identity"

eval_t = build_eval_transform()
_cache = {}


def load(path):
    m = DeepFakeResNet50Enhanced(num_classes=2, pretrained=False, freeze_early_layers=False)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()


@torch.no_grad()
def get_logits(ckpt, data_dir, split):
    key = (ckpt, data_dir, split)
    if key not in _cache:
        ds = CelebDFDataset(f"{data_dir}/{split}", eval_t, eval_t)
        model = load(ckpt)
        labs, outs = [], []
        for images, y in DataLoader(ds, batch_size=8, shuffle=False):
            outs.append(model(images.to(device)).cpu())
            labs.extend(y.tolist())
        _cache[key] = (np.array(labs), torch.cat(outs))
    return _cache[key]


def resnet_probs(general_ckpt, spec_ckpt, data_dir, split):
    y, g = get_logits(general_ckpt, data_dir, split)
    logits = g if spec_ckpt is None else MAIN_W * g + SPEC_W * get_logits(spec_ckpt, data_dir, split)[1]
    return y, F.softmax(logits, dim=1)[:, REAL_LABEL].numpy()


def yolo_labels(split):
    labs = []
    for cls, lab in [("real", 1), ("fake", 0)]:
        folder = os.path.join(YOLO_DATA, split, cls)
        labs += [lab for f in sorted(os.listdir(folder)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return np.array(labs)


entries = []
for label, data_dir, g, s in CONFIGS:
    try:
        vy, vp = resnet_probs(g, s, data_dir, "val")
        ty, tp = resnet_probs(g, s, data_dir, "test")
        entries.append((label, vy, vp, ty, tp))
    except Exception as e:
        print(f"skipping {label}: {e}")
for label, tag in YOLO_RUNS:
    try:
        vp = np.load(f"checkpoints/{tag}_val_probs.npy")
        tp = np.load(f"checkpoints/{tag}_test_probs.npy")
        vy, ty = yolo_labels("val"), yolo_labels("test")
        assert len(vy) == len(vp) and len(ty) == len(tp), "label/probability length mismatch"
        entries.append((label, vy, vp, ty, tp))
    except Exception as e:
        print(f"skipping {label}: {e}")


def rates(y, p, t):
    pred = p >= t
    rr = pred[y == 1].mean()
    fr = (~pred[y == 0]).mean()
    prec = (pred & (y == 1)).sum() / max(pred.sum(), 1)
    return rr, fr, prec


def sweep(y, p):
    best_t, best_rr = None, -1.0
    for t in THRESHOLDS:
        rr, fr, _ = rates(y, p, t)
        if fr >= MIN_FAKE_RECALL and rr > best_rr:
            best_t, best_rr = t, rr
    if best_t is None:
        best_t = max(THRESHOLDS, key=lambda t: sum(rates(y, p, t)[:2]))
    return best_t


print("\nA) FIXED 0.5 CUTOFF on VALIDATION")
print("   paper's 0.5 report: real P 0.74 / R 0.63, fake R 0.96, acc ~0.91, ROC AUC 0.916, PR AUC 0.982")
print(f"{'config':<28}{'val R/F':>10}{'acc':>7}{'realP':>7}{'realR':>7}{'fakeR':>7}{'ROC':>7}{'PRreal':>8}{'PRfake':>8}")
for label, vy, vp, ty, tp in entries:
    rr, fr, prec = rates(vy, vp, 0.5)
    acc = ((vp >= 0.5).astype(int) == vy).mean()
    counts = f"{(vy == 1).sum()}/{(vy == 0).sum()}"
    print(f"{label:<28}{counts:>10}{acc:>7.3f}{prec:>7.3f}{rr:>7.3f}{fr:>7.3f}"
          f"{roc_auc_score(vy, vp):>7.3f}{average_precision_score(vy, vp):>8.3f}{average_precision_score(1 - vy, 1 - vp):>8.3f}")

print("\nB) THRESHOLD: picked AND scored on VAL (paper-style, optimistic) vs picked on VAL, scored on TEST (honest)")
print("   rule: maximize real recall subject to fake recall >= 0.90")
print(f"{'config':<28}{'thr':>8}{'VALrealR':>10}{'VALfakeR':>10}{'TESTrealR':>11}{'TESTfakeR':>11}")
for label, vy, vp, ty, tp in entries:
    t = sweep(vy, vp)
    vr, vf, _ = rates(vy, vp, t)
    tr, tf, _ = rates(ty, tp, t)
    print(f"{label:<28}{t:>8.3f}{vr:>10.3f}{vf:>10.3f}{tr:>11.3f}{tf:>11.3f}")