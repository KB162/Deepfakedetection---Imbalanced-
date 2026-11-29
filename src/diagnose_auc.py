"""
Diagnostic: how well does each model RANK real above fake on the validation set?
AUC ~0.5 = no signal. AUC >= 0.8 = signal exists, threshold tuning can use it.
"""

import sys
sys.path.append("src")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from dataset import CelebDFDataset, build_eval_transform, REAL_LABEL
from models_v2 import DeepFakeResNet50Enhanced

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

CHECKPOINTS = {
    "general_v5": "checkpoints/resnet50_v5_more_epochs_lower_lr.pt",
    "specialist_amp8": "checkpoints/specialist_amp8.pt",
    "specialist_v2": "checkpoints/specialist_v2.pt",
}

eval_t = build_eval_transform()
val_loader = DataLoader(CelebDFDataset("data/celebdf_frames/val", eval_t, eval_t), batch_size=8, shuffle=False)


@torch.no_grad()
def real_probs(model):
    labels, probs = [], []
    for images, y in val_loader:
        p = F.softmax(model(images.to(device)), dim=1)[:, REAL_LABEL]
        labels.extend(y.tolist())
        probs.extend(p.cpu().tolist())
    return np.array(labels), np.array(probs)


for name, path in CHECKPOINTS.items():
    model = DeepFakeResNet50Enhanced(num_classes=2, pretrained=False, freeze_early_layers=True)
    model.load_state_dict(torch.load(path, map_location=device))
    model = model.to(device).eval()
    labels, probs = real_probs(model)
    print(f"{name}: val ROC AUC = {roc_auc_score(labels, probs):.3f}")