"""
Face-cropped frames for the identity-disjoint split (data/identity_split.json).
train: 10 frames per real video, 2 per fake video. val/test: 1 middle frame per video.
"""

import json
import os
import sys
sys.path.append("src")

import cv2

from preprocess_faces import crop_face, read_middle_frame
from preprocess_multiframe import read_frames

SPLIT_JSON = "data/identity_split.json"
OUT_ROOT = "data/celebdf_faces_identity"
FRAMES_PER_VIDEO = {"real": 10, "fake": 2}  # train only, same as V7


def main():
    with open(SPLIT_JSON) as f:
        split = json.load(f)["videos"]

    for split_name in ["train", "val", "test"]:
        for cls in ["real", "fake"]:
            videos = split[split_name][cls]
            out_dir = os.path.join(OUT_ROOT, split_name, cls)
            os.makedirs(out_dir, exist_ok=True)
            saved = fallback = failed = 0

            for i, path in enumerate(videos):
                name = os.path.splitext(os.path.basename(path))[0]
                if split_name == "train":
                    frames = read_frames(path, FRAMES_PER_VIDEO[cls])
                    names = [f"{name}_f{j}.jpg" for j in range(len(frames))]
                else:
                    fr = read_middle_frame(path)
                    frames = [fr] if fr is not None else []
                    names = [f"{name}.jpg"]

                if not frames:
                    failed += 1
                    continue
                for fr, fname in zip(frames, names):
                    crop, ok = crop_face(fr)
                    fallback += (not ok)
                    cv2.imwrite(os.path.join(out_dir, fname), crop)
                    saved += 1
                if (i + 1) % 100 == 0:
                    print(f"  [{split_name}/{cls}] {i + 1}/{len(videos)} videos")

            pct = 100 * fallback / saved if saved else 0
            print(f"[{split_name}/{cls}] videos: {len(videos)}, images saved: {saved}, "
                  f"fallback crops: {fallback} ({pct:.1f}%), videos failed: {failed}")


if __name__ == "__main__":
    main()