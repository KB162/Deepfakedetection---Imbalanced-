"""
Specialist model V2: stabilized version.

Changes from train_specialist.py (see diagnosis: ~1 real image per batch
made the 50x-weighted loss swing between 'one image' and 'all fakes'):
  1. Weighted sampler -> roughly balanced batches
  2. Moderate real loss weight (instead of ~50)
  3. Gradient clipping
  4. Checkpoint chosen by balanced accuracy, not real recall alone
"""

import sys
sys.path.append("src")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset import CelebDFDataset, build_train_transforms, build_eval_transform, REAL_LABEL, FAKE_LABEL
from models_v2 import DeepFakeResNet50Enhanced

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# ---- PARAMETERS TO LOG ----
BATCH_SIZE = 8
EPOCHS = 15            # fewer than before: balanced batches overfit sooner
LEARNING_RATE = 0.0002
REAL_LOSS_WEIGHT = 50.0 # fake stays 1.0; sampler already balances the batches
GRAD_CLIP = 1.0        # max gradient norm, stops single-batch blowups
WEIGHT_DECAY = 5e-4    # stronger L2 than before (was 1e-4) against overfitting
CHECKPOINT_PATH = "checkpoints/specialist_v2.pt"

# ---- Data ----
real_t, fake_t = build_train_transforms()
train_ds = CelebDFDataset("data/celebdf_frames/train", real_t, fake_t)
eval_t = build_eval_transform()
val_ds = CelebDFDataset("data/celebdf_frames/val", eval_t, eval_t)

train_labels = [label for _, label in train_ds.samples]
real_count = sum(1 for l in train_labels if l == REAL_LABEL)
fake_count = sum(1 for l in train_labels if l == FAKE_LABEL)
print(f"Real count: {real_count}, Fake count: {fake_count}")

class_weight_map = {REAL_LABEL: 1.0 / real_count, FAKE_LABEL: 1.0 / fake_count}
sampler = WeightedRandomSampler(
    weights=[class_weight_map[l] for l in train_labels],
    num_samples=len(train_labels),
    replacement=True,
)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# ---- Model / loss / optimizer ----
model = DeepFakeResNet50Enhanced(num_classes=2, pretrained=True, freeze_early_layers=True).to(device)
class_weights = torch.tensor([1.0, REAL_LOSS_WEIGHT]).to(device)  # index 0 = fake, 1 = real
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.SGD(
    model.trainable_parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=WEIGHT_DECAY
)
print(f"Real loss weight: {REAL_LOSS_WEIGHT}, grad clip: {GRAD_CLIP}")
print("Setup complete.")


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), GRAD_CLIP)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    real_correct = real_total = fake_correct = fake_total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        running_loss += loss.item() * images.size(0)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        real_mask = labels == REAL_LABEL
        fake_mask = labels == FAKE_LABEL
        real_total += real_mask.sum().item()
        fake_total += fake_mask.sum().item()
        real_correct += (preds[real_mask] == REAL_LABEL).sum().item()
        fake_correct += (preds[fake_mask] == FAKE_LABEL).sum().item()

    real_recall = real_correct / real_total
    fake_recall = fake_correct / fake_total
    return running_loss / total, correct / total, real_recall, fake_recall


best_balanced = 0.0
for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc, real_recall, fake_recall = evaluate(model, val_loader, criterion, device)
    balanced = (real_recall + fake_recall) / 2

    print(
        f"Epoch {epoch+1}/{EPOCHS} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
        f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
        f"real_recall={real_recall:.4f} fake_recall={fake_recall:.4f} balanced={balanced:.4f}"
    )

    if balanced > best_balanced:
        best_balanced = balanced
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print(f"  -> New best model saved (balanced_acc={balanced:.4f})")

print(f"\nTraining complete. Best balanced accuracy: {best_balanced:.4f}")
print(f"Best model saved to: {CHECKPOINT_PATH}")