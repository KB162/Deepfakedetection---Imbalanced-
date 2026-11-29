"""
training script v2 - baseline architecture + WEIGHTED SAMPLING 
goad : improve the real class recall by showing the model real and fake images at roughly equal freq duing training instead of natural 86/14 imbalance

everything else - architecture , loss , optimiser remains the same as trin_resnet.py -- we are isolatiing the effect of weighted sampling specifically 
so we know how much it contributes 

"""
import sys 
sys.path.append("src")

import torch 
import torch.nn as nn 
from torch.utils.data import DataLoader , WeightedRandomSampler

from dataset import CelebDFDataset , build_train_transforms , build_eval_transform , REAL_LABEL , FAKE_LABEL
from models import DeepFakeResNet50Baseline

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"using devices:{device}")

BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 0.0005

#build dataset (same as the before one)
real_transform, fake_transform = build_train_transforms()
train_ds = CelebDFDataset("data/celebdf_frames/train", real_transform, fake_transform)

eval_transform = build_eval_transform()
val_ds = CelebDFDataset("data/celebdf_frames/val", eval_transform, eval_transform)

#new weifhted random sample 
#for each sample we compute a "weight " inversely proportional to how common its class is 
#rare calss (real) - gets a high weight meaning they are morelikely to be picked each time a batch is assembles 
labels = [label for _, label in train_ds.samples]
real_count = sum(1 for l in labels if l == REAL_LABEL)
fake_count = sum(1 for l in labels if l == FAKE_LABEL)

print(f"real count: {real_count} , fake count: {fake_count}")

#parameter to log 
#sampling weight formula = 1 / class_count 
# a real image gets 1/623 , a fake image gets weight 1/3947
#real images end up with much higher relative weight -- meaning they are picked more often
#realtive to their scarcity 
class_weight_map = {REAL_LABEL: 1.0 / real_count, FAKE_LABEL: 1.0 / fake_count}
sample_weights = [class_weight_map[label] for label in labels]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),  # draw the same total number of samples per epoch
    replacement=True,  # allows the same image to be picked more than once per epoch
)

# NOTE: when using a sampler, we do NOT also set shuffle=True --
# the sampler already controls the order/selection, they're mutually exclusive.
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)


# ---- Model, loss, optimizer (same as baseline) ----
model = DeepFakeResNet50Baseline(num_classes=2, pretrained=True).to(device)

# We can now use EQUAL class weights in the loss, since the sampler
# is already doing the balancing work at the data level. Using both
# weighted loss AND weighted sampling at full strength would over-correct.
criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0]).to(device))

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE,
    momentum=0.9,
    weight_decay=1e-4,
)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

print("Setup complete.")
print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

def train_one_epoch(model, loader , optimizer , criterion , device):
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

def evaluate(model, loader , criterion , device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for images , labels in loader:
        images , labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs , labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return  running_loss / total , correct / total

# ---- main training loop 
best_val_acc = 0.0 
CHECKPOINT_PATH = "checkpoints/resnet50_v2_weighted_sampling.pt"

for epoch in range(EPOCHS):
    train_loss , train_acc = train_one_epoch(model , train_loader, optimizer , criterion , device)
    val_loss,val_acc = evaluate(model ,val_loader , criterion , device)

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



