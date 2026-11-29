import os
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = "data/celebdf_faces_identity"

for split in ["train", "test"]:
    sides, sizes, labels = [], [], []
    for cls, lab in [("real", 1), ("fake", 0)]:
        folder = f"{ROOT}/{split}/{cls}"
        for f in os.listdir(folder):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            p = os.path.join(folder, f)
            with Image.open(p) as im:
                sides.append(im.size[0])
            sizes.append(os.path.getsize(p))
            labels.append(lab)
    y = np.array(labels)
    for name, v in [("crop side (px)", sides), ("file bytes", sizes)]:
        v = np.array(v, dtype=float)
        print(f"{split:<6} {name:<15} median real {np.median(v[y == 1]):>8.0f} | median fake {np.median(v[y == 0]):>8.0f} | AUC alone {roc_auc_score(y, v):.3f}")