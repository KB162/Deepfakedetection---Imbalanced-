"""
multi-frame train set same video level split as before same fucntion same see 
"""
"""
Multi-frame TRAIN set. Same video-level split as before (same function, same seed).
Val/test are copied unchanged from data/celebdf_faces.
"""

import os
import shutil
import sys
sys.path.append("src")

import cv2
import numpy as np

from preprocess import collect_videos, split_videos
from preprocess_faces import crop_face

CELEBDF_ROOT = "celeb-DF"
SRC_ROOT = "data/celebdf_faces"
OUT_ROOT = "data/celebdf_faces_multi"

# ---- PARAMETERS TO LOG ----
FRAMES_PER_VIDEO = {"real": 10, "fake": 2}  # more frames from the minority class


def read_frames(path, k):
    """k evenly spaced frames between 10% and 90% of the video."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(0.1 * n, 0.9 * n, k).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def main():
    real_videos = collect_videos(CELEBDF_ROOT, ["celeb-real", "YouTube-real"])
    fake_videos = collect_videos(CELEBDF_ROOT, ["celeb-synthesis"])
    train_videos = {
        "real": split_videos(real_videos)["train"],
        "fake": split_videos(fake_videos)["train"],
    }

    for cls, videos in train_videos.items():
        out_dir = os.path.join(OUT_ROOT, "train", cls)
        os.makedirs(out_dir, exist_ok=True)
        saved = fallback = 0
        for i, path in enumerate(videos):
            name = os.path.splitext(os.path.basename(path))[0]
            for j, frame in enumerate(read_frames(path, FRAMES_PER_VIDEO[cls])):
                crop, ok = crop_face(frame)
                fallback += (not ok)
                cv2.imwrite(os.path.join(out_dir, f"{name}_f{j}.jpg"), crop)
                saved += 1
            if (i + 1) % 100 == 0:
                print(f"  [train/{cls}] {i + 1}/{len(videos)} videos")
        print(f"[train/{cls}] saved {saved} frames from {len(videos)} videos, fallback crops: {fallback}")

    for split in ["val", "test"]:
        dst = os.path.join(OUT_ROOT, split)
        if not os.path.exists(dst):
            shutil.copytree(os.path.join(SRC_ROOT, split), dst)
            print(f"copied {split} from {SRC_ROOT}")


if __name__ == "__main__":
    main()