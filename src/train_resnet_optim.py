"""
Optimizer ablation on the identity-disjoint data. Everything is identical between runs
(model, data, weighted sampler, plain CE, AUC checkpointing) except the optimizer.
Usage: python3 src/train_resnet_optim.py --optimizer adamw --lr 1e-4 --out checkpoints/resnet_adamw.pt
"""

import argparse
import sys
sys.path.append("src")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score

from dataset import CelebDFDataset, build_train_transforms, build_eval_transform, REAL_LABEL, FAKE_LABEL
from models_v2 import DeepFakeResNet50Enhanced

parser = argparse.ArgumentParser()
parser.add_argument("--optimizer", choices=["sgd", "adamw"], required=True)
parser.add_argument("--lr", type=float, required=True)
parser.add_argument("--weight_decay", type=float, default=None)
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--out", required=True)
args = parser.parse_args()

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DATA = "data/celebdf_faces_identity"
BATCH_SIZE = 8
torch.manual_seed(0)

real_t, fake_t = build_train_transforms()
train_ds = CelebDFDataset(f"{DATA}/train", real_t, fake_t)
eval_t = build_eval_transform()
val_ds = CelebDFDataset(f"{DATA}/val", eval_t, eval_t)

train_labels = [lab for _, lab in train_ds.samples]
n_real = sum(1 for lab in train_labels if lab == REAL_LABEL)
n_fake = sum(1 for lab in train_labels if lab == FAKE_LABEL)
cw = {REAL_LABEL: 1.0 / n_real, FAKE_LABEL: 1.0 / n_fake}
sampler = WeightedRandomSampler([cw[lab] for lab in train_labels], num_samples=len(train_labels), replacement=True)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

model = DeepFakeResNet50Enhanced(num_classes=2, pretrained=True, freeze_early_layers=False).to(device)
criterion = nn.CrossEntropyLoss()

if args.optimizer == "sgd":
    wd = args.weight_decay if args.weight_decay is not None else 1e-4
    optimizer = torch.optim.SGD(model.trainable_parameters(), lr=args.lr, momentum=0.9, weight_decay=wd)
else:
    wd = args.weight_decay if args.weight_decay is not None else 1e-2
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=wd)
print(f"optimizer={args.optimizer} lr={args.lr} weight_decay={wd} epochs={args.epochs} batch={BATCH_SIZE}")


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
def val_auc():
    model.eval()
    labs, probs = [], []
    for images, y in val_loader:
        p = F.softmax(model(images.to(device)), dim=1)[:, REAL_LABEL]
        labs.extend(y.tolist())
        probs.extend(p.cpu().tolist())
    return roc_auc_score(np.array(labs), np.array(probs))


best = 0.0
for epoch in range(args.epochs):
    loss, acc = train_one_epoch()
    auc = val_auc()
    print(f"Epoch {epoch+1}/{args.epochs} | train_loss={loss:.4f} train_acc={acc:.4f} | val_auc={auc:.4f}")
    if auc > best:
        best = auc
        torch.save(model.state_dict(), args.out)
        print(f"  -> New best model saved (val_auc={auc:.4f})")
print(f"\nBest val AUC: {best:.4f} -> {args.out}")