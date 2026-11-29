"""
compare the general only , specialist only and ensemble under one protocol
pick the threshold on val (max real recall subject to fake recall >= 0.90)
report on TEST with that threshold no resyuning

"""
"""
Compare general-only, specialist-only and ensemble under ONE protocol:
  - pick the threshold on VAL (max real recall subject to fake recall >= 0.90)
  - report on TEST with that threshold, no re-tuning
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

GENERAL_CKPT = "checkpoints/general_v7_multi.pt"
SPECIALIST_CKPT = "checkpoints/specialist_v3_multi.pt"
MAIN_WEIGHT, SPEC_WEIGHT = 0.6, 0.4
MIN_FAKE_RECALL = 0.90
THRESHOLDS = np.concatenate([np.logspace(-4, -2, 9), np.linspace(0.01, 0.99, 99)])

eval_t = build_eval_transform()
val_loader = DataLoader(CelebDFDataset("data/celebdf_faces_multi/val", eval_t, eval_t), batch_size=8, shuffle=False)
test_loader = DataLoader(CelebDFDataset("data/celebdf_faces_multi/test", eval_t, eval_t), batch_size=8, shuffle=False)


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
    real_recall = pred_real[is_real].mean()
    fake_recall = (~pred_real[~is_real]).mean()
    tp = (pred_real & is_real).sum()
    precision = tp / pred_real.sum() if pred_real.sum() > 0 else 0.0
    return real_recall, fake_recall, precision


def pick_threshold(labs, probs):
    best_t, best_real = None, -1.0
    for t in THRESHOLDS:
        rr, fr, _ = rates(labs, probs, t)
        if fr >= MIN_FAKE_RECALL and rr > best_real:
            best_t, best_real = t, rr
    if best_t is None:  # constraint unreachable -> best balanced accuracy
        best_t = max(THRESHOLDS, key=lambda t: sum(rates(labs, probs, t)[:2]))
    return best_t


general, specialist = load(GENERAL_CKPT), load(SPECIALIST_CKPT)
val_y, val_g = get_logits(general, val_loader)
_, val_s = get_logits(specialist, val_loader)
test_y, test_g = get_logits(general, test_loader)
_, test_s = get_logits(specialist, test_loader)

configs = {
    "general_v7 only": (val_g, test_g),
    "specialist_amp8 only": (val_s, test_s),
    "ensemble 0.6/0.4": (MAIN_WEIGHT * val_g + SPEC_WEIGHT * val_s, MAIN_WEIGHT * test_g + SPEC_WEIGHT * test_s),
}

print(f"{'config':<22}{'valAUC':>8}{'thr':>8}{'valRR':>8}{'testRR':>8}{'testFR':>8}{'testPrec':>9}")
for name, (v_logits, t_logits) in configs.items():
    vp, tp_ = real_probs(v_logits), real_probs(t_logits)
    auc = roc_auc_score(val_y, vp)
    t = pick_threshold(val_y, vp)
    v_rr, _, _ = rates(val_y, vp, t)
    t_rr, t_fr, t_prec = rates(test_y, tp_, t)
    print(f"{name:<22}{auc:>8.3f}{t:>8.3f}{v_rr:>8.3f}{t_rr:>8.3f}{t_fr:>8.3f}{t_prec:>9.3f}")