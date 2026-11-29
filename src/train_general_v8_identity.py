"""
general model v6 -  full fine tune (nothing frozen) chekpoint chosen by validation ROC AUC instead of overall acccuracy or real recall
"""
import sys 
sys.path.append("src")

import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as F 
from torch.utils.data import DataLoader , WeightedRandomSampler
from sklearn.metrics import roc_auc_score

from dataset import CelebDFDataset ,build_train_transforms ,build_eval_transform , REAL_LABEL , FAKE_LABEL
from models_v2 import DeepFakeResNet50Enhanced

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("using the device: {device}")

#parameters to log 
BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 0.0002
CHECKPOINT_PATH = "checkpoints/general_v8_identity.pt"

real_t , fake_t = build_train_transforms()

train_ds = CelebDFDataset("data/celebdf_faces_identity/train" , real_t , fake_t)
eval_t = build_eval_transform()
val_ds = CelebDFDataset("data/celebdf_faces_identity/val" , eval_t , eval_t)

train_labels = [label for _, label in train_ds.samples]
real_count = sum(1 for l in train_labels if l == REAL_LABEL)
fake_count = sum(1 for l in train_labels if l == FAKE_LABEL)
class_weight_map = {REAL_LABEL: 1.0 / real_count , FAKE_LABEL: 1.0/ fake_count}
sampler = WeightedRandomSampler(
    weights=[class_weight_map[1] for l in train_labels],
    num_samples=len(train_labels),
    replacement=True,
)

train_loader = DataLoader(train_ds , batch_size = BATCH_SIZE , sampler = sampler)
val_loader = DataLoader(val_ds , batch_size = BATCH_SIZE , shuffle = False)

#changed : freeze early layer = false -> every layer trains 
model = DeepFakeResNet50Enhanced(num_classes=2 , pretrained=True , freeze_early_layers=False).to(device)
criterion = nn.CrossEntropyLoss() 
optimizer = torch.optim.SGD(model.trainable_parameters() , lr = LEARNING_RATE , momentum=0.9 , weight_decay=1e-4)
print(f"Trainable params: {sum(p.numel() for p in model.trainable_parameters()):,}")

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
    all_labels, all_probs = [], []
    for images, labels in val_loader:
        probs = F.softmax(model(images.to(device)), dim=1)[:, REAL_LABEL]
        all_labels.extend(labels.tolist())
        all_probs.extend(probs.cpu().tolist())
    y, p = np.array(all_labels), np.array(all_probs)
    preds = (p >= 0.5).astype(int)
    real_recall = (preds[y == REAL_LABEL] == REAL_LABEL).mean()
    fake_recall = (preds[y == FAKE_LABEL] == FAKE_LABEL).mean()
    return roc_auc_score(y, p), real_recall, fake_recall


best_auc = 0.0
for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch()
    auc, real_recall, fake_recall = evaluate()
    print(
        f"Epoch {epoch+1}/{EPOCHS} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
        f"val_auc={auc:.4f} | real_recall@0.5={real_recall:.4f} fake_recall@0.5={fake_recall:.4f}"
    )
    if auc > best_auc:
        best_auc = auc
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print(f"  -> New best model saved (val_auc={auc:.4f})")

print(f"\nTraining complete. Best val AUC: {best_auc:.4f}")
print(f"Best model saved to: {CHECKPOINT_PATH}")
