"""
Bootstrap error bars for the test-set comparison (general vs specialist vs ensemble).
Thresholds are picked ONCE on validation (same protocol as compare_final_multi.py) and then
kept fixed; the TEST set is resampled with replacement to see how much the numbers move.
"""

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

DATA = "data/celebdf_faces_multi"
GENERAL_CKPT = "checkpoints/general_v7_multi.pt"
SPECIALIST_CKPT = "checkpoints/specialist_v3_multi.pt"
MAIN_WEIGHT, SPEC_WEIGHT = 0.6, 0.4
MIN_FAKE_RECALL = 0.90
THRESHOLDS = np.concatenate([np.logspace(-4, -2, 9), np.linspace(0.01, 0.99, 99)])
N_BOOT = 2000
rng = np.random.default_rng(0)

eval_t = build_eval_transform()
val_loader = DataLoader(CelebDFDataset(f"{DATA}/val", eval_t, eval_t), batch_size=8, shuffle=False)
test_loader = DataLoader(CelebDFDataset(f"{DATA}/test", eval_t, eval_t), batch_size=8, shuffle=False)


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
    return pred_real[is_real].mean(), (~pred_real[~is_real]).mean()


def pick_threshold(labs, probs):
    best_t, best_real = None, -1.0
    for t in THRESHOLDS:
        rr, fr = rates(labs, probs, t)
        if fr >= MIN_FAKE_RECALL and rr > best_real:
            best_t, best_real = t, rr
    if best_t is None:
        best_t = max(THRESHOLDS, key=lambda t: sum(rates(labs, probs, t)))
    return best_t


general, specialist = load(GENERAL_CKPT), load(SPECIALIST_CKPT)
val_y, val_g = get_logits(general, val_loader)
_, val_s = get_logits(specialist, val_loader)
test_y, test_g = get_logits(general, test_loader)
_, test_s = get_logits(specialist, test_loader)

configs = {
    "general_v7": (val_g, test_g),
    "specialist_v3": (val_s, test_s),
    "ensemble": (MAIN_WEIGHT * val_g + SPEC_WEIGHT * val_s, MAIN_WEIGHT * test_g + SPEC_WEIGHT * test_s),
}
names = list(configs)

thr, test_probs, test_pred = {}, {}, {}
for n, (v_logits, t_logits) in configs.items():
    thr[n] = pick_threshold(val_y, real_probs(v_logits))   # picked on VAL only
    test_probs[n] = real_probs(t_logits)
    test_pred[n] = test_probs[n] >= thr[n]

real_idx = np.where(test_y == REAL_LABEL)[0]
fake_idx = np.where(test_y == FAKE_LABEL)[0]
stats = {n: {"rr": [], "fr": [], "auc": []} for n in names}

for _ in range(N_BOOT):
    r = rng.choice(real_idx, size=len(real_idx), replace=True)
    f = rng.choice(fake_idx, size=len(fake_idx), replace=True)
    y = np.concatenate([np.ones(len(r)), np.zeros(len(f))])
    for n in names:
        stats[n]["rr"].append(test_pred[n][r].mean())
        stats[n]["fr"].append((~test_pred[n][f]).mean())
        stats[n]["auc"].append(roc_auc_score(y, np.concatenate([test_probs[n][r], test_probs[n][f]])))


def fmt(point, arr):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"


print(f"\n{'config':<15}{'thr':>7}  {'real recall':<22}{'fake recall':<22}{'test AUC':<22}")
for n in names:
    rr, fr = rates(test_y, test_probs[n], thr[n])
    auc = roc_auc_score(test_y, test_probs[n])
    print(f"{n:<15}{thr[n]:>7.3f}  {fmt(rr, stats[n]['rr']):<22}{fmt(fr, stats[n]['fr']):<22}{fmt(auc, stats[n]['auc']):<22}")

print("\nPaired differences, ensemble minus general_v7 (same bootstrap samples):")
for key, label in [("rr", "real recall"), ("fr", "fake recall"), ("auc", "test AUC")]:
    d = np.array(stats["ensemble"][key]) - np.array(stats["general_v7"][key])
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"  {label:<12} mean diff {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  share of resamples where ensemble is better: {(d > 0).mean():.2f}")