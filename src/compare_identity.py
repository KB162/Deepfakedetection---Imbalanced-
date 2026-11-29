
"""
Identity-disjoint comparison: general V8 vs specialist V4 vs ensemble.
Thresholds picked on VAL (max real recall s.t. fake recall >= 0.90), reported on TEST.
Bootstrap resamples PEOPLE (clusters), not videos. Each test video is assigned to the
first person id in its filename (fakes involve two people, so this is an approximation).
"""

import os
import re
import sys
sys.path.append("src")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from dataset import CelebDFDataset, build_eval_transform, REAL_LABEL, FAKE_LABEL
from models_v2 import DeepFakeResNet50Enhanced

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

DATA = "data/celebdf_faces_identity"
GENERAL_CKPT = "checkpoints/general_v8_identity.pt"
SPECIALIST_CKPT = "checkpoints/specialist_v4_identity.pt"
MAIN_WEIGHT, SPEC_WEIGHT = 0.6, 0.4   # paper's weights, not tuned
MIN_FAKE_RECALL = 0.90
THRESHOLDS = np.concatenate([np.logspace(-4, -2, 9), np.linspace(0.01, 0.99, 99)])
N_BOOT = 2000
rng = np.random.default_rng(0)

eval_t = build_eval_transform()
val_ds = CelebDFDataset(f"{DATA}/val", eval_t, eval_t)
test_ds = CelebDFDataset(f"{DATA}/test", eval_t, eval_t)
val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)  # order matches test_ds.samples


def load(path):
    m = DeepFakeResNet50Enhanced(num_classes=2, pretrained=False, freeze_early_layers=False)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()


@torch.no_grad()
def get_logits(model, loader):
    labs, outs = [], []
    for images, y in loader:
        outs.append(model(images.to(device)).cpu())
        labs.extend(y.tolist())
    return np.array(labs), torch.cat(outs)


def real_probs(logits):
    return F.softmax(logits, dim=1)[:, REAL_LABEL].numpy()


def rates(labs, probs, t):
    pred_real = probs >= t
    is_real = labs == REAL_LABEL
    rr = pred_real[is_real].mean()
    fr = (~pred_real[~is_real]).mean()
    prec = (pred_real & is_real).sum() / max(pred_real.sum(), 1)
    return rr, fr, prec


def pick_threshold(labs, probs):
    best_t, best_rr = None, -1.0
    for t in THRESHOLDS:
        rr, fr, _ = rates(labs, probs, t)
        if fr >= MIN_FAKE_RECALL and rr > best_rr:
            best_t, best_rr = t, rr
    if best_t is None:
        best_t = max(THRESHOLDS, key=lambda t: sum(rates(labs, probs, t)[:2]))
    return best_t


general, specialist = load(GENERAL_CKPT), load(SPECIALIST_CKPT)
val_y, val_g = get_logits(general, val_loader)
_, val_s = get_logits(specialist, val_loader)
test_y, test_g = get_logits(general, test_loader)
_, test_s = get_logits(specialist, test_loader)

configs = {
    "general_v8": (val_g, test_g),
    "specialist_v4": (val_s, test_s),
    "ensemble": (MAIN_WEIGHT * val_g + SPEC_WEIGHT * val_s, MAIN_WEIGHT * test_g + SPEC_WEIGHT * test_s),
}
names = list(configs)

# cluster = first person id in the filename
clusters = np.array([re.findall(r"id\d+", os.path.basename(p))[0] for p, _ in test_ds.samples])
people = np.unique(clusters)
members = {p: np.where(clusters == p)[0] for p in people}
print(f"test people (clusters): {len(people)}")

thr, tprob, tpred, vauc = {}, {}, {}, {}
for n, (v_logits, t_logits) in configs.items():
    vp = real_probs(v_logits)
    vauc[n] = roc_auc_score(val_y, vp)
    thr[n] = pick_threshold(val_y, vp)          # VAL only
    tprob[n] = real_probs(t_logits)
    tpred[n] = tprob[n] >= thr[n]

stats = {n: {"rr": [], "fr": [], "auc": []} for n in names}
for _ in range(N_BOOT):
    idx = np.concatenate([members[p] for p in rng.choice(people, size=len(people), replace=True)])
    y = test_y[idx]
    if y.min() == y.max():
        continue
    for n in names:
        pr = tpred[n][idx]
        stats[n]["rr"].append(pr[y == REAL_LABEL].mean())
        stats[n]["fr"].append((~pr[y == FAKE_LABEL]).mean())
        stats[n]["auc"].append(roc_auc_score(y, tprob[n][idx]))
    # paired diffs reuse the same resample because they are computed from the same lists in order


def fmt(point, arr):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"


print(f"\n{'config':<15}{'valAUC':>7}{'thr':>7}  {'test real recall':<22}{'test fake recall':<22}{'test AUC':<22}{'prec':>6}")
for n in names:
    rr, fr, prec = rates(test_y, tprob[n], thr[n])
    auc = roc_auc_score(test_y, tprob[n])
    print(f"{n:<15}{vauc[n]:>7.3f}{thr[n]:>7.3f}  {fmt(rr, stats[n]['rr']):<22}{fmt(fr, stats[n]['fr']):<22}{fmt(auc, stats[n]['auc']):<22}{prec:>6.3f}")

print("\nPaired differences, ensemble minus general_v8 (people-level bootstrap):")
for key, label in [("rr", "real recall"), ("fr", "fake recall"), ("auc", "test AUC")]:
    d = np.array(stats["ensemble"][key]) - np.array(stats["general_v8"][key])
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"  {label:<12} mean diff {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")