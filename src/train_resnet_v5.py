"""
in this version we are keeping the version 4 with more epochs from 10 -> 20 and lower learning rate as noisy real_recall values suggest the optimiser might be overshooting / oscillationg rather than converging smoothly
step size = 12 - scaled proportionallity to new epoch count 
"""
import sys 
sys.path.append("src")
import torch 
import torch.nn as nn 
from torch.utils.data import DataLoader , WeightedRandomSampler

from dataset import CelebDFDataset , build_train_transforms , build_eval_transform , REAL_LABEL , FAKE_LABEL
from models_v2 import DeepFakeResNet50Enhanced

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"using device : {device}") 

BATCH_SIZE = 8
EPOCHS = 25
LEARNING_RATE = 0.0002

#dataset 
real_transform, fake_transform = build_train_transforms()
train_ds = CelebDFDataset("data/celebdf_frames/train", real_transform, fake_transform)

eval_transform = build_eval_transform()
val_ds = CelebDFDataset("data/celebdf_frames/val", eval_transform, eval_transform)

# ---- Weighted sampler (same as before) ----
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

#model 
model = DeepFakeResNet50Enhanced(num_classes=2 , pretrained=True , freeze_early_layers=True).to(device)

#changed parameter to lof : loss weight = [0.7 , 2.0]
#fake gets 0.7 (deemphasised since sampling already boosts real freq) , real gets 2.0 (extra emphasis so that when model does see a real omage being wrong it costs more than 2x a fake mistake)
#this stacks with weighted sampling rather than replacing it 

class_weights = torch.tensor([0.7 , 2.0]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.SGD(
    model.trainable_parameters(),
    lr = LEARNING_RATE,
    momentum=0.9,
    weight_decay=1e-4,
)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer , step_size=12, gamma = 0.1)

print("set up complete :" )
print(f"train samples {len(train_ds)} , Val samples : {len(val_ds)}")

def train_one_epoch(model , loader , optimizer , criterion , device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images , labels in loader :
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
def evaluate_with_real_recall(model , loader , criterion , device):
    """
    changed from before this now also computes real class recall specifically not just overall loss / accuracy 

    real recall = (real images correctly identified as real / total real images)
    """    
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    real_correct = 0
    real_total = 0

    for images , labels in loader :
        images , labels = images.to(device) , labels.to(device)

        outputs = model(images)
        loss = criterion(outputs , labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        #new track real - class specific correctness 
        real_mask = (labels == REAL_LABEL) #which samples int his batch are real 
        real_total += real_mask.sum().item() #how many real samples in total
        real_correct += (preds[real_mask] == REAL_LABEL).sum().item() #how many we git right 

    avg_loss = running_loss/ total
    accuracy = correct / total
    real_recall = real_correct / real_total if real_total > 0 else 0.0 

    return avg_loss , accuracy , real_recall
  

# CHANGED: we now track best_real_recall instead of best_val_acc,
# and save the checkpoint whenever REAL RECALL improves.
best_real_recall = 0.0
CHECKPOINT_PATH = "checkpoints/resnet50_v5_more_epochs_lower_lr.pt"

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc, real_recall = evaluate_with_real_recall(model, val_loader, criterion, device)

    scheduler.step()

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

