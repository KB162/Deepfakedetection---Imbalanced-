"""
Ensemble of the general model (V5) and the specialist model, with a
decision-threshold sweep (paper Sections 3.5-3.6).

Workflow:
  1. Combine logits: 0.6 * general + 0.4 * specialist
  2. Convert to P(real) with softmax
  3. Sweep thresholds on the VALIDATION set to pick the best one
  4. Apply that threshold ONCE to the TEST set for the final numbers
"""

import sys
sys.path.append("src")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

from dataset import CelebDFDataset, build_eval_transform, REAL_LABEL, FAKE_LABEL
from models_v2 import DeepFakeResNet50Enhanced

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

GENERAL_CKPT = "checkpoints/resnet50_v3_enhanced.pt"
SPECIALIST_CKPT = "checkpoints/specialist_amp8.pt"

# PARAMETERS TO LOG (paper Section 3.5 / 3.6)
MAIN_WEIGHT = 0.6        # how much the general model's logits count
SPECIALIST_WEIGHT = 0.4  # how much the specialist's logits count
MIN_FAKE_RECALL = 0.90   # sweep constraint: don't sacrifice fake recall below this


def load_model(path):
    model = DeepFakeResNet50Enhanced(num_classes=2, pretrained=False, freeze_early_layers=True)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


general = load_model(GENERAL_CKPT)
specialist = load_model(SPECIALIST_CKPT)

eval_t = build_eval_transform()
val_loader = DataLoader(CelebDFDataset("data/celebdf_frames/val", eval_t, eval_t), batch_size=8, shuffle=False)
test_loader = DataLoader(CelebDFDataset("data/celebdf_frames/test", eval_t, eval_t), batch_size=8, shuffle=False)


@torch.no_grad()
def get_real_probs(loader):
    """Returns (true_labels, P(real)) for every image in the loader."""
    all_labels, all_probs = [], []
    for images, labels in loader:
        images = images.to(device)
        logits = MAIN_WEIGHT * general(images) + SPECIALIST_WEIGHT * specialist(images)
        probs = F.softmax(logits, dim=1)[:, REAL_LABEL]
        all_labels.extend(labels.tolist())
        all_probs.extend(probs.cpu().tolist())
    return np.array(all_labels), np.array(all_probs)


def recalls_at(labels, probs, t):
    preds = (probs >= t).astype(int)  # 1 = predicted real, 0 = predicted fake
    real_recall = (preds[labels == REAL_LABEL] == REAL_LABEL).mean()
    fake_recall = (preds[labels == FAKE_LABEL] == FAKE_LABEL).mean()
    return real_recall, fake_recall


def sweep_threshold(labels, probs):
    """Best real recall subject to fake recall >= MIN_FAKE_RECALL."""
    best_t, best_real = None, -1.0
    for t in np.linspace(0.01, 0.99, 99):
        real_r, fake_r = recalls_at(labels, probs, t)
        if fake_r >= MIN_FAKE_RECALL and real_r > best_real:
            best_t, best_real = t, real_r
    if best_t is None:  # no threshold met the constraint -> fall back to balanced accuracy
        print("No threshold met the fake-recall constraint; using best balanced accuracy instead.")
        scores = [(sum(recalls_at(labels, probs, t)) / 2, t) for t in np.linspace(0.01, 0.99, 99)]
        best_t = max(scores)[1]
    return best_t


# ---- 1. Pick the threshold on the VALIDATION set ----
val_labels, val_probs = get_real_probs(val_loader)
best_t = sweep_threshold(val_labels, val_probs)
real_r, fake_r = recalls_at(val_labels, val_probs, best_t)
print(f"\nBest threshold (picked on val): {best_t:.2f}")
print(f"Val real recall: {real_r:.3f} | Val fake recall: {fake_r:.3f}")

# ---- 2. Final numbers on the TEST set (threshold chosen above, no peeking) ----
test_labels, test_probs = get_real_probs(test_loader)

for name, t in [("default threshold 0.50", 0.5), (f"tuned threshold {best_t:.2f}", best_t)]:
    preds = (test_probs >= t).astype(int)
    print(f"\n--- TEST SET, {name} ---")
    print(classification_report(test_labels, preds, target_names=["fake", "real"], digits=3))