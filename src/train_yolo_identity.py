"""
YOLOv11 classification on the identity-disjoint face data, paper settings (Section 5.1):
640 px, RandAugment, 10 epochs (milestone) or 30 (final), nano or small.
Usage: python3 src/train_yolo_identity.py --model yolo11n-cls.pt --epochs 10
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="yolo11n-cls.pt")  # or yolo11s-cls.pt
parser.add_argument("--epochs", type=int, default=10)     # paper: 10, then 30
parser.add_argument("--imgsz", type=int, default=640)     # paper: 640
parser.add_argument("--batch", type=int, default=16)      # drop to 8 if you hit a memory error
args = parser.parse_args()

tag = f"identity_{Path(args.model).stem}_{args.epochs}ep_{args.imgsz}px"
model = YOLO(args.model)
results = model.train(
    data="data/celebdf_faces_identity",   # uses train/ and val/ (val picks best.pt)
    epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device="mps",
    project="yolo_runs", name=tag,
    auto_augment="randaugment",           # paper's setting, set explicitly
    seed=0,
)
best = Path(results.save_dir) / "weights" / "best.pt"
print("\nsave_dir:", results.save_dir)
print("best weights:", best)
print("last weights:", best.with_name("last.pt"))