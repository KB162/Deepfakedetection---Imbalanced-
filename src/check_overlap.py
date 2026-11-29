"""
Leakage check for data/celebdf_faces_multi:
  1. Does any VIDEO appear in both train and val/test?  (must be 0)
  2. How many val/test images involve a person id that also appears in train?
"""

import os
import re

ROOT = "data/celebdf_faces_multi"


def video_name(fname):
    """'id0_0000_f3.jpg' -> 'id0_0000' (strip extension and the _fN frame suffix)."""
    return re.sub(r"_f\d+$", "", os.path.splitext(fname)[0])


def list_files(split):
    names = []
    for cls in ["real", "fake"]:
        names += os.listdir(os.path.join(ROOT, split, cls))
    return [n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))]


def person_ids(fname):
    return set(re.findall(r"id\d+", fname))


train_files = list_files("train")
train_videos = {video_name(n) for n in train_files}
train_ids = set().union(*(person_ids(n) for n in train_files))
print(f"train: {len(train_files)} images, {len(train_videos)} videos, {len(train_ids)} person ids")

for split in ["val", "test"]:
    files = list_files(split)
    videos = {video_name(n) for n in files}
    shared_videos = videos & train_videos
    with_ids = [n for n in files if person_ids(n)]
    seen = [n for n in with_ids if person_ids(n) & train_ids]

    print(f"\n{split}: {len(files)} images, {len(videos)} videos")
    print(f"  videos also in train: {len(shared_videos)}   <- must be 0")
    if with_ids:
        pct = 100 * len(seen) / len(with_ids)
        print(f"  of {len(with_ids)} images with an 'idN' in the name, {len(seen)} ({pct:.0f}%) involve a person id that also appears in train")
    print(f"  images with no 'idN' in the name (YouTube-real): {len(files) - len(with_ids)} -> identity can't be checked from filenames")