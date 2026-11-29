"""
V7 (face crops, multi-frame train): pick threshold on VAL, report on TEST.
"""

import sys
sys.path.append("src")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, classification_report

from dataset import CelebDFDataset, build_eval_transform, REAL_LABEL, FAKE_LABEL
from models_v2 import DeepFakeResNet50Enhanced

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CKPT = "checkpoints/general_v7_multi.pt"
DATA = "data/celebdf_faces_multi"
MIN_FAKE_RECALL = 0.90
THRESHOLDS = np.concatenate([np.logspace(-4, -2, 9), np.linspace(0.01, 0.99, 99)])

eval_t = build_eval_transform()
val_loader = DataLoader(CelebDFDataset(f"{DATA}/val", eval_t, eval_t), batch_size=8, shuffle=False)
test_loader = DataLoader(CelebDFDataset(f"{DATA}/test", eval_t, eval_t), batch_size=8, shuffle=False)

model = DeepFakeResNet50Enhanced(num_classes=2, pretrained=False, freeze_early_layers=False)
model.load_state_dict(torch.load(CKPT, map_location=device))
model = model.to(device).eval()


@torch.no_grad()
def real_probs(loader):
    labs, probs = [], []
    for images, y in loader:
        p = F.softmax(model(images.to(device)), dim=1)[:, REAL_LABEL]
        labs.extend(y.tolist())
        probs.extend(p.cpu().tolist())
    return np.array(labs), np.array(probs)


def rates(labs, probs, t):
    pred_real = probs >= t
    is_real = labs == REAL_LABEL
    rr = pred_real[is_real].mean()
    fr = (~pred_real[~is_real]).mean()
    prec = (pred_real & is_real).sum() / max(pred_real.sum(), 1)
    return rr, fr, prec


vy, vp = real_probs(val_loader)
ty, tp = real_probs(test_loader)

best_t, best_rr = None, -1.0
for t in THRESHOLDS:
    rr, fr, _ = rates(vy, vp, t)
    if fr >= MIN_FAKE_RECALL and rr > best_rr:
        best_t, best_rr = t, rr
if best_t is None:
    best_t = max(THRESHOLDS, key=lambda t: sum(rates(vy, vp, t)[:2]))

print(f"val AUC = {roc_auc_score(vy, vp):.3f} | TEST AUC = {roc_auc_score(ty, tp):.3f}")
print(f"threshold picked on val: {best_t:.3f}")
for name, t in [("0.50", 0.5), (f"tuned {best_t:.3f}", best_t)]:
    preds = (tp >= t).astype(int)
    print(f"\n--- TEST, threshold {name} ---")
    print(classification_report(ty, preds, target_names=["fake", "real"], digits=3))