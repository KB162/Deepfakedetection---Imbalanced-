"""
training script : v3 enhanced archi + weighted sampling 

changes from V2 
- uses deepfakeresnet50enhanced (deeper head + layer freezing)
instead of deepfakeresnet50baseline 

- Optimizer now only updates model.trainable_parameters() (layer3,
    layer4, and the new head) - NOT the frozen early layers.

verything else (weighted sampling, loss, learning rate) stays the
same as V2, so we can isolate the effect of the architecture change.
"""

import sys
sys.path.append("src")

import torch 
import torch.nn as nn 
from torch.utils.data import DataLoader , WeightedRandomSampler

from dataset import CelebDFDataset,  build_train_transforms , build_eval_transform , REAL_LABEL,FAKE_LABEL
from models_v2 import DeepFakeResNet50Enhanced

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"using device : {device}")

BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE= 0.0005

#dataset same as v2 
# ---- Datasets (same as V2) ----
real_transform, fake_transform = build_train_transforms()
train_ds = CelebDFDataset("data/celebdf_frames/train", real_transform, fake_transform)

eval_transform = build_eval_transform()
val_ds = CelebDFDataset("data/celebdf_frames/val", eval_transform, eval_transform)


# ---- Weighted sampler (same as V2) ----
labels = [label for _, label in train_ds.samples]
real_count = sum(1 for l in labels if l == REAL_LABEL)
fake_count = sum(1 for l in labels if l == FAKE_LABEL)
print(f"Real count: {real_count}, Fake count: {fake_count}")

class_weight_map = {REAL_LABEL: 1.0 / real_count, FAKE_LABEL: 1.0 / fake_count}
sample_weights = [class_weight_map[label] for label in labels]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True,
)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

model = DeepFakeResNet50Enhanced(num_classes=2 , pretrained = True , freeze_early_layers=True).to(device)
criterion = nn.CrossEntropyLoss(weight= torch.tensor([1.0,1.0]).to(device))

# CHANGED: optimizer only sees trainable_parameters(), not all param
# This means the optimizer won't even attempt to compute updates for
# the frozen layers that makes it  slightly more efficient, and guarantees they
# truly stay fixed.

optimizer = torch.optim.SGD(
    model.trainable_parameters(),
    lr=LEARNING_RATE,
    momentum=0.9,
    weight_decay=1e-4,
)

scheduler = torch.optim.lr_scheduler.StepLR(optimizer , step_size=7 , gamma = 0.1)
print("Setup complete.")
print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

def train_one_epoch(model , loader , optimizer , criterion , device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader :
        images , labels = images.to(device) , labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs , labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total , correct / total

@torch.no_grad()
def evaluate(model , loader , cirterion , device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images , labels in loader:
        images,labels = images.to(device) , labels.to(device)

        outputs = model(images)
        loss = criterion(outputs ,labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total

best_val_acc = 0.0
CHECKPOINT_PATH = "checkpoints/resnet50_v3_enhanced.pt"

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)

    scheduler.step()

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
        f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
    )

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print(f"  -> New best model saved (val_acc={val_acc:.4f})")

print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
print(f"Best model saved to: {CHECKPOINT_PATH}")


