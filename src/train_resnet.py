"""trainigng script for the baseline ResNet-50 model
this is our "does the pipline work ent to end test before we do some advanced techniques
"""

import sys 
sys.path.append("src")
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CelebDFDataset , build_train_transforms , build_eval_transform
from models import DeepFakeResNet50Baseline


#---- parameter to log : device 
# MPS - apples metal performace shaders - M3 GPU
#falls back to cpu if mps isnt available for some reason
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("using device: {device}")

# parameter to log : batchsize = 8
#using 128 on gpu / 16 on cpu 
#out 8gb unified memoru budget on M3
BATCH_SIZE = 8 
EPOCHS = 10

#baseline learning rate = 0.0005

LEARNING_RATE = 0.0005

#-------------build datasets-----------

#training set gets augmentation(differenetial real/fake from dataset.py)
real_transform , fake_transform = build_train_transforms()
train_ds = CelebDFDataset("data/celebdf_frames/train" , real_transform , fake_transform)

#validation gets no augmentation - we want to evaluate on clean unaltered images to get the true sense of performance of our model
eval_transform = build_eval_transform()
val_ds = CelebDFDataset("data/celebdf_frames/val" , eval_transform , eval_transform)

train_loader = DataLoader(train_ds , batch_size =BATCH_SIZE , shuffle = True) 
val_loader = DataLoader(val_ds , batch_size=BATCH_SIZE , shuffle = False)

# -- build model --
model = DeepFakeResNet50Baseline(num_classes = 2, pretrained=True).to(device) 

# class weights = [1.5 , 0.8]
#weight 0.8, index 1 = real gets weight 1.5. Since real is rarer,
# we penalize the model MORE for getting real examples wrong -- this
# nudges it to pay more attention to the minority class, even in the
# simple baseline (before we add more advanced imbalance techniques).

class_weights = torch.tensor([0.8, 1.5]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

#optimiseer - sgd , momemtum = 0.9 , weight decay = 1e-4
#sgd + momemtum - momemtum helps the optimiser keep moving in the consistent direction - speeding convergence
#weight decay : small penalty on large weight , another anti overfitting measure (L2 reguralisation)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr = LEARNING_RATE,
    momentum=0.9,
    weight_decay=1e-4,
)

#lr scheduler = stepLR , step_size =7 , gamma =0.1
#every 7 epoch - multiply the learning rate by 0.1 
#take bigger learning steps ealry on and smaller / carefully taken steps later as the model gets close to a good solution

scheduler = torch.optim.lr_scheduler.StepLR(optimizer , step_size=7 , gamma=0.1)

print("Setup complete.")
print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

#train_one_epoch - 1.for every batch we run images through the model 
#2.measure how wromg the predictions are (loss)
#3. figure out how to nudge every weight to be less wrong 
#4.then actually update the parameters 


def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Runs one full pass through the training data.
    Returns average loss and accuracy for this epoch.
    """
    model.train()       # tells the model we're in training mode (affects Dropout, BatchNorm)

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        # --- Forward pass ---
        optimizer.zero_grad()    # clear gradients from the previous batch
        outputs = model(images)  # get raw logits, shape [batch_size, 2]
        loss = criterion(outputs, labels)  # compute how wrong we were

        # --- Backward pass ---
        loss.backward()   # compute gradients (how to adjust weights to reduce loss)
        optimizer.step()  # actually update the weights using those gradients

        # --- Track stats ---
        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)  # pick the class with highest score
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()  # tells PyTorch we don't need gradients here -- saves memory/time
def evaluate(model, loader, criterion, device):
    """
    Runs one full pass through validation data, WITHOUT updating weights.
    Just measures how well the model currently performs.
    """
    model.eval()        # tells the model we're in evaluation mode (affects Dropout, BatchNorm)

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy
#main training loop 
best_val_acc = 0.0
CHECKPOINT_PATH = "checkpoints/resnet50_baseline.pt"

for epoch in range(EPOCHS):
    train_loss , train_acc = train_one_epoch(model , train_loader , optimizer ,criterion ,device)
    val_loss , val_acc = evaluate(model , val_loader , criterion , device)

    scheduler.step() #update hte learning rate acc to the stepLR schedule
    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
        f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
    )

    # Save the model only when it's the best we've seen so far on validation.
    # This protects us from saving an over-trained/worse-performing model
    # if performance degrades in later epochs.
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print(f"  -> New best model saved (val_acc={val_acc:.4f})")

print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
print(f"Best model saved to: {CHECKPOINT_PATH}")
