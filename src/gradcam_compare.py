"""
Grad-CAM for ResNet (general V8) and YOLO on the SAME test images (identity-disjoint split).
CAM target = the 'real' class score in both models, so red = evidence for REAL.
Usage: python3 src/gradcam_compare.py --yolo <best.pt> --imgsz 224
"""

import argparse
import os
import sys
sys.path.append("src")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from ultralytics import YOLO

from dataset import CelebDFDataset, build_eval_transform, REAL_LABEL
from models_v2 import DeepFakeResNet50Enhanced

parser = argparse.ArgumentParser()
parser.add_argument("--yolo", required=True)
parser.add_argument("--imgsz", type=int, default=224)
parser.add_argument("--k", type=int, default=4)
args = parser.parse_args()

DATA = "data/celebdf_faces_identity"
RESNET_CKPT = "checkpoints/general_v8_identity.pt"
OUT_DIR = "heatmaps"
os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cpu")  # CPU: hooks and gradients are simplest and safest here


class GradCAM:
    def __init__(self, net, layer, class_idx):
        self.net, self.class_idx = net, class_idx
        self.acts = self.grads = None
        layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x):
        self.net.zero_grad()
        out = self.net(x)
        if isinstance(out, (list, tuple)):
            out = out[1] if len(out) > 1 else out[0]  # YOLO eval returns (probs, logits): use logits
        out[0, self.class_idx].backward()
        assert self.grads is not None, "no gradient reached the hooked layer"
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(dim=1))[0]
        cam = (cam / (cam.max() + 1e-8)).detach().numpy().astype(np.float32)
        return cam, F.softmax(out.detach(), dim=1)[0, self.class_idx].item()


# ---- ResNet ----
resnet = DeepFakeResNet50Enhanced(num_classes=2, pretrained=False, freeze_early_layers=False)
resnet.load_state_dict(torch.load(RESNET_CKPT, map_location=device))
resnet.eval()
resnet_cam = GradCAM(resnet, resnet.model.layer4, REAL_LABEL)
resnet_tf = build_eval_transform()

# ---- YOLO ----
yolo = YOLO(args.yolo)
yolo_ref = YOLO(args.yolo)  # untouched copy for the sanity check (no hooks attached)
real_idx = [k for k, v in yolo.names.items() if v == "real"][0]
ynet = yolo.model.float().eval()
for p in ynet.parameters():
    p.requires_grad_(True)
print("last YOLO layers:", [type(m).__name__ for m in ynet.model[-3:]])  # expect ... C2PSA, Classify
yolo_cam = GradCAM(ynet, ynet.model[-2], real_idx)
yolo_tf = transforms.Compose([transforms.Resize((args.imgsz, args.imgsz)), transforms.ToTensor()])

# ---- choose images by the ResNet's P(real) ----
test_ds = CelebDFDataset(f"{DATA}/test", resnet_tf, resnet_tf)
probs = []
with torch.no_grad():
    for images, _ in DataLoader(test_ds, batch_size=16, shuffle=False):
        probs.extend(F.softmax(resnet(images), dim=1)[:, REAL_LABEL].tolist())
probs = np.array(probs)
paths = [p for p, _ in test_ds.samples]
labels = np.array([l for _, l in test_ds.samples])


def pick(label, highest):
    idx = np.where(labels == label)[0]
    order = idx[np.argsort(probs[idx])]
    return list(order[::-1][:args.k] if highest else order[:args.k])


groups = {
    "real_caught_confident": pick(1, True),
    "real_missed": pick(1, False),
    "fake_false_alarm": pick(0, True),
    "fake_confident_correct": pick(0, False),
}


def overlay(img, cam):
    base = np.array(img.resize((256, 256))).astype(np.float32) / 255
    heat = plt.cm.jet(cv2.resize(cam, (256, 256)))[..., :3]
    return np.clip(0.55 * base + 0.45 * heat, 0, 1)


with open(f"{OUT_DIR}/selected_images.txt", "w") as f:
    for name, idxs in groups.items():
        f.write(f"{name}\n" + "\n".join(paths[i] for i in idxs) + "\n\n")

first = True
for name, idxs in groups.items():
    fig, axes = plt.subplots(3, len(idxs), figsize=(3 * len(idxs), 9), squeeze=False)
    for col, i in enumerate(idxs):
        img = Image.open(paths[i]).convert("RGB")
        rc, rp = resnet_cam(resnet_tf(img).unsqueeze(0))
        yc, yp = yolo_cam(yolo_tf(img).unsqueeze(0))
        if first:  # sanity check: wrapper P(real) should be close to Ultralytics' own prediction
            ref = float(yolo_ref.predict(paths[i], imgsz=args.imgsz, device="cpu", verbose=False)[0].probs.data[real_idx])
            print(f"sanity check YOLO P(real): Grad-CAM wrapper {yp:.3f} vs predict() {ref:.3f} (should be close)")
            first = False
        axes[0, col].imshow(img.resize((256, 256)))
        axes[0, col].set_title(os.path.basename(paths[i])[:18], fontsize=8)
        axes[1, col].imshow(overlay(img, rc))
        axes[1, col].set_title(f"ResNet P(real)={rp:.2f}", fontsize=9)
        axes[2, col].imshow(overlay(img, yc))
        axes[2, col].set_title(f"YOLO P(real)={yp:.2f}", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(name, fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{name}.png", dpi=120)
    plt.close(fig)
    print("saved", f"{OUT_DIR}/{name}.png")