"""
evaluates the trained baseline ResNet-50 Model on the validation set , with PER-CLASS breakdown - not just the overall accuracy

Its our key diagonstic step : overall acuracy can be misleading when class are imbalanced (86% fake and 14% real in val set)
a model that just predicts "fake" for everything would also score ~86% accuracy without learning anything useful 
we need to see the precision / recall specifically for the REAL class to know if the model is working or not 
"""
import sys 
sys.path.append("src")
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

from dataset import CelebDFDataset, build_eval_transform
from models import DeepFakeResNet50Baseline

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"using device : {device}")

CHECKPOINT_PATH = "checkpoints/resnet50_baseline.pt"

#load our best saved model 
#pretrained = False because we are loading out trained weights mot the original ImageNet ones 
model = DeepFakeResNet50Baseline(num_classes=2 , pretrained=False).to(device)

model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
model.eval() #evaluation mode : disables dropout , uses fixed batch normalisation 

#load validation set 
#no augmentation for evalusation we want to test on clean real images 
eval_transform = build_eval_transform()
val_ds = CelebDFDataset("data/celebdf_frames/val" , eval_transform,eval_transform)
val_loader = DataLoader(val_ds, batch_size =8 , shuffle=False)

#run inference int he entire validataion set 
all_preds = []
all_labels = []

with torch.no_grad(): #no need to track gradients we are not training 
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu() # pick highest score class

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

# print per class metrics 
print("classification report (baseline model)")
report = classification_report(
    all_labels , all_preds , target_names=["fake" , "real"], digits=3
    )
print(report)

#save the report to a text file too for records 

with open("checkpoints/baseline_eval_report.txt", "w") as f:
    f.write("Baseline ResNet-50 Evaluation on Validation Set\n")
    f.write("=" * 50 + "\n\n")
    f.write(report)

print("Report also saved to: checkpoints/baseline_eval_report.txt")
