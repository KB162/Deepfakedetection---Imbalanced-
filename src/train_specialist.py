"""
specialist model training 

unlike our general model - this model is trained with class weighting towards the real class so agressively that we expect it to get worse at fake one 
in exchange of being very good at real 

we will later combine this specialist predictions with out general model predictions (ensemble) rather than specialist alone 

unlike v2-v5, this script does NOT use weighted sampling. We
rely purely on loss weighting here,  the extreme weight alone is meant
to do all the work of biasing the model toward real.
"""


import sys
sys.path.append("src")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CelebDFDataset, build_train_transforms, build_eval_transform, REAL_LABEL, FAKE_LABEL
from models_v2 import DeepFakeResNet50Enhanced

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"using device : {device}")

BATCH_SIZE = 8
#hyperparameters 
EPOCHS = 25 
LEARNING_RATE = 0.0002

real_transform , fake_transform = build_train_transforms()
train_ds = CelebDFDataset("data/celebdf_frames/train" , real_transform , fake_transform)

eval_transform = build_eval_transform()
val_ds = CelebDFDataset("data/celebdf_frames/val" , eval_transform , eval_transform)

#plain shuffling = true here not weighted sampling - the extreme loss weight below is our only imbalance correction mechanism
#for the specialist model - to isolate the effect 

train_loader = DataLoader(train_ds , batch_size=BATCH_SIZE , shuffle=True)
val_loader = DataLoader(val_ds , batch_size=BATCH_SIZE , shuffle=True)

#model 
model = DeepFakeResNet50Enhanced(num_classes=2 , pretrained=True , freeze_early_layers=True).to(device)

#parameter to log : specialist real class weight formula 

labels_list = [label for _, label in train_ds.samples]
real_count = sum(1 for l in labels_list if l == REAL_LABEL)
fake_count = sum(1 for l in labels_list if l == FAKE_LABEL)

AMPLIFICATION_FACTOR = 8.0      #this should balance it out - 6.34 weight  
w_real = (fake_count / real_count) * AMPLIFICATION_FACTOR
w_fake = 1.0     # fake stays at baseline weight

print(f"Real count: {real_count}, Fake count: {fake_count}")
print(f"Specialist class weights -- fake: {w_fake}, real: {w_real:.2f}")

class_weights = torch.tensor([w_fake, w_real]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.SGD(
    model.trainable_parameters(),
    lr=LEARNING_RATE,
    momentum=0.9,
    weight_decay=1e-4,
)

print("Setup complete.")
print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_with_real_recall(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    real_correct = 0
    real_total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        real_mask = (labels == REAL_LABEL)
        real_total += real_mask.sum().item()
        real_correct += (preds[real_mask] == REAL_LABEL).sum().item()

    avg_loss = running_loss / total
    accuracy = correct / total
    real_recall = real_correct / real_total if real_total > 0 else 0.0

    return avg_loss, accuracy, real_recall


best_real_recall = 0.0
CHECKPOINT_PATH = "checkpoints/specialist_amp8.pt"

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc, real_recall = evaluate_with_real_recall(model, val_loader, criterion, device)

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
        f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
        f"real_recall={real_recall:.4f}"
    )

    if real_recall > best_real_recall:
        best_real_recall = real_recall
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print(f"  -> New best model saved (real_recall={real_recall:.4f})")

print(f"\nTraining complete. Best real recall: {best_real_recall:.4f}")
print(f"Best model saved to: {CHECKPOINT_PATH}")