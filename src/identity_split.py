"""
Identity-disjoint split for Celeb-DF (DRY RUN: builds the split and prints counts; extracts nothing).

Strict rule: a video goes into a split only if EVERY person id in its filename belongs to that
split's id set. Videos whose ids span two splits are dropped.
  Celeb-real:      id{A}_{n}.mp4        -> ids {A}
  Celeb-synthesis: id{A}_id{B}_{n}.mp4  -> ids {A, B}
YouTube-real has numeric names (identity unknown).
"""

import json
import os
import random
import re

CELEBDF_ROOT = "celeb-DF"
OUT_JSON = "data/identity_split.json"

# ---- PARAMETERS TO LOG ----
SEED = 42
N_TEST_IDS = 13
N_VAL_IDS = 13
INCLUDE_YOUTUBE_IN_TRAIN = False  # unknown identities; False keeps the claim clean


def ids_in(name):
    return set(re.findall(r"id\d+", name))


def list_videos(sub):
    folder = os.path.join(CELEBDF_ROOT, sub)
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(".mp4")]


real_videos = list_videos("celeb-real")
fake_videos = list_videos("celeb-synthesis")
youtube_videos = list_videos("YouTube-real")

real_ids = {i for v in real_videos for i in ids_in(os.path.basename(v))}
fake_ids = {i for v in fake_videos for i in ids_in(os.path.basename(v))}
people = sorted(real_ids | fake_ids, key=lambda s: int(s[2:]))
print(f"person ids: {len(people)} total ({len(real_ids)} in Celeb-real, {len(fake_ids - real_ids)} only in fake filenames)")

random.Random(SEED).shuffle(people)
test_ids = set(people[:N_TEST_IDS])
val_ids = set(people[N_TEST_IDS:N_TEST_IDS + N_VAL_IDS])
train_ids = set(people[N_TEST_IDS + N_VAL_IDS:])
groups = {"train": train_ids, "val": val_ids, "test": test_ids}
assert not (train_ids & val_ids) and not (train_ids & test_ids) and not (val_ids & test_ids)


def assign(video):
    ids = ids_in(os.path.basename(video))
    for split, members in groups.items():
        if ids and ids <= members:
            return split
    return None  # ids span two splits -> dropped


result = {s: {"real": [], "fake": []} for s in groups}
for v in real_videos:
    s = assign(v)
    if s:
        result[s]["real"].append(v)

dropped_fake = 0
for v in fake_videos:
    s = assign(v)
    if s is None:
        dropped_fake += 1
    else:
        result[s]["fake"].append(v)

if INCLUDE_YOUTUBE_IN_TRAIN:
    result["train"]["real"] += youtube_videos

print(f"\n{'split':<7}{'people':>8}{'real vids':>11}{'fake vids':>11}{'fake:real':>11}")
for s in groups:
    r, f = len(result[s]["real"]), len(result[s]["fake"])
    print(f"{s:<7}{len(groups[s]):>8}{r:>11}{f:>11}{(f / r if r else 0):>11.1f}")
print(f"\nfake videos dropped (ids span two splits): {dropped_fake} of {len(fake_videos)}")
print(f"YouTube-real: {len(youtube_videos)} videos ({'added to train' if INCLUDE_YOUTUBE_IN_TRAIN else 'excluded'})")

os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
with open(OUT_JSON, "w") as f:
    json.dump({"groups": {k: sorted(v) for k, v in groups.items()}, "videos": result}, f, indent=1)
print(f"saved split to {OUT_JSON}")