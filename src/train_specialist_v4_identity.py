"""
Specialist V3 (paper Section 3.4) on the face-cropped multi-frame data.
w_real = (fake_count / real_count) * 8.0, plain cross-entropy, no sampler (as in the paper).
Checkpoint chosen by validation ROC AUC.
"""

import sys
sys.path.append("src")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from dataset import CelebDFDataset, build_train_transforms, build_eval_transform, REAL_LABEL, FAKE_LABEL
from models_v2 import DeepFakeResNet50Enhanced

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# ---- PARAMETERS TO LOG ----
DATA = "data/celebdf_faces_identity"
BATCH_SIZE = 8
EPOCHS = 15            # paper: 25 -- shortened for time, log this deviation
LEARNING_RATE = 0.0002
AMPLIFICATION = 8.0    # paper Section 3.4
CHECKPOINT_PATH = "checkpoints/specialist_v4_identity.pt"

real_t, fake_t = build_train_transforms()
train_ds = CelebDFDataset(f"{DATA}/train", real_t, fake_t)
eval_t = build_eval_transform()
val_ds = CelebDFDataset(f"{DATA}/val", eval_t, eval_t)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)  # no sampler, as in the paper
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

labels_list = [lab for _, lab in train_ds.samples]
real_count = sum(1 for lab in labels_list if lab == REAL_LABEL)
fake_count = sum(1 for lab in labels_list if lab == FAKE_LABEL)
w_real = (fake_count / real_count) * AMPLIFICATION
print(f"real={real_count} fake={fake_count} -> class weights: fake 1.0, real {w_real:.2f}")

model = DeepFakeResNet50Enhanced(num_classes=2, pretrained=True, freeze_early_layers=False).to(device)
criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, w_real]).to(device))  # index 0 = fake, 1 = real
optimizer = torch.optim.SGD(model.trainable_parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=1e-4)


def train_one_epoch():
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate():
    model.eval()
    labs, probs = [], []
    for images, y in val_loader:
        p = F.softmax(model(images.to(device)), dim=1)[:, REAL_LABEL]
        labs.extend(y.tolist())
        probs.extend(p.cpu().tolist())
    y, p = np.array(labs), np.array(probs)
    preds = (p >= 0.5).astype(int)
    return roc_auc_score(y, p), (preds[y == REAL_LABEL] == REAL_LABEL).mean(), (preds[y == FAKE_LABEL] == FAKE_LABEL).mean()


best_auc = 0.0
for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch()
    auc, rr, fr = evaluate()
    print(f"Epoch {epoch+1}/{EPOCHS} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
          f"val_auc={auc:.4f} | real_recall@0.5={rr:.4f} fake_recall@0.5={fr:.4f}")
    if auc > best_auc:
        best_auc = auc
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print(f"  -> New best model saved (val_auc={auc:.4f})")

print(f"\nTraining complete. Best val AUC: {best_auc:.4f}")