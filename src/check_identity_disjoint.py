import os
import re

ROOT = "data/celebdf_faces_identity"


def ids_of(split):
    ids = set()
    for cls in ["real", "fake"]:
        for n in os.listdir(f"{ROOT}/{split}/{cls}"):
            ids.update(re.findall(r"id\d+", n))
    return ids


tr, va, te = ids_of("train"), ids_of("val"), ids_of("test")
print(f"people: train {len(tr)}, val {len(va)}, test {len(te)}")
print("train & val: ", sorted(tr & va), " <- must be empty")
print("train & test:", sorted(tr & te), " <- must be empty")
print("val & test:  ", sorted(va & te), " <- must be empty")