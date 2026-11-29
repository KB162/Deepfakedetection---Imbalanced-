"""
Evaluates the trained YOLOv11 classification model with a PER-CLASS
breakdown (precision/recall/f1), matching our ResNet evaluation
reports for consistency.
"""

from ultralytics import YOLO
from sklearn.metrics import classification_report
import os


# ---- Point this at wherever your training run actually saved ----
# Check the "save_dir" printed at the end of training to confirm this path.
MODEL_PATH = "runs/classify/yolo_runs/deepfake_yolo11n-4/weights/best.pt"

model = YOLO(MODEL_PATH)

# ---- Run predictions on the validation set ----
# Ultralytics classification models can predict directly on a folder,
# and infer labels from subfolder names, similar to how we did it manually.
val_dir = "data/celebdf_frames/val"

all_preds = []
all_labels = []

# class_names[0] and class_names[1] -- YOLO auto-assigns indices based
# on alphabetical folder order, so "fake" (f) comes before "real" (r).
# Let's confirm this explicitly rather than assume.
print("Model class names:", model.names)

for class_name, true_label in [("fake", 0), ("real", 1)]:
    class_folder = os.path.join(val_dir, class_name)
    for fname in os.listdir(class_folder):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img_path = os.path.join(class_folder, fname)

        result = model.predict(img_path, verbose=False)[0]
        pred_class_idx = result.probs.top1  # predicted class index

        all_preds.append(pred_class_idx)
        all_labels.append(true_label)

print(f"\nEvaluated {len(all_labels)} validation images")

report = classification_report(
    all_labels, all_preds, target_names=["fake", "real"], digits=3
)
print("\n--- Classification Report (YOLOv11n) ---")
print(report)

with open("checkpoints/yolo_10ep_noaug_eval_report.txt", "w") as f:
    f.write("YOLOv11n Classification Baseline Evaluation on Validation Set\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Model class names: {model.names}\n\n")
    f.write(report)

print("Report saved to: checkpoints/yolo_eval_report.txt")