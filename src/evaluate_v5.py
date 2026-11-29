"""
Evaluates the V5 model (enhanced architecture + weighted sampling +
loss weighting + more epochs + lower learning rate) on the
validation set, with full per-class breakdown.
"""

import sys
sys.path.append("src")

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

from dataset import CelebDFDataset, build_eval_transform
from models_v2 import DeepFakeResNet50Enhanced


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

CHECKPOINT_PATH = "checkpoints/resnet50_v5_more_epochs_lower_lr.pt"

model = DeepFakeResNet50Enhanced(num_classes=2, pretrained=False, freeze_early_layers=True).to(device)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
model.eval()

eval_transform = build_eval_transform()
val_ds = CelebDFDataset("data/celebdf_frames/val", eval_transform, eval_transform)
val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

print("\n--- Classification Report (V5 Model) ---")
report = classification_report(
    all_labels, all_preds, target_names=["fake", "real"], digits=3
)
print(report)

with open("checkpoints/v5_eval_report.txt", "w") as f:
    f.write("V5 (More Epochs + Lower LR) ResNet-50 Evaluation on Validation Set\n")
    f.write("=" * 50 + "\n\n")
    f.write(report)

print("Report also saved to: checkpoints/v5_eval_report.txt")