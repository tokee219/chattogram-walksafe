"""
Split the images into train / val / test (70 / 15 / 15).
Now there are THREE classes: Encroached, NotFootpath, Unencroached.
Copies of the same picture (Roboflow "-Copy" and ".rf.<hash>" names) are
kept together, so a picture and its twin never end up in different groups.

Run in Colab after mounting Google Drive:
    python src/prepare_dataset.py
"""
import os
import re
import shutil
import random
from PIL import Image

SRC = "/content/drive/MyDrive/Chattogram_WalkSafe/FootpathVision"
DST = "/content/dataset_v2"
CLASSES = ["Encroached", "NotFootpath", "Unencroached"]
EXTS = (".jpg", ".jpeg", ".png")

random.seed(42)


def list_images(folder):
    """Return all image paths inside a folder (also inside subfolders)."""
    out = []
    for root, _, names in os.walk(folder):
        for n in names:
            if n.lower().endswith(EXTS):
                out.append(os.path.join(root, n))
    return sorted(out)


def is_ok(path):
    """Return True if the image file can be opened (not corrupted)."""
    try:
        Image.open(path).verify()
        return True
    except Exception:
        return False


def group_key(path):
    """Give copies of the same picture the same key."""
    name = os.path.splitext(os.path.basename(path))[0].lower()
    name = re.sub(r"[_-]?(png|jpg|jpeg)\.rf\.[0-9a-f]+$", "", name)
    name = re.sub(r"-copy(\s*\(\d+\))?$", "", name)
    return name


def main():
    shutil.rmtree(DST, ignore_errors=True)

    for cls in CLASSES:
        files = [f for f in list_images(os.path.join(SRC, cls)) if is_ok(f)]

        groups = {}
        for f in files:
            groups.setdefault(group_key(f), []).append(f)

        keys = list(groups.keys())
        random.shuffle(keys)

        total = len(files)
        parts = {"train": [], "val": [], "test": []}
        count = 0
        for k in keys:
            if count < 0.70 * total:
                split = "train"
            elif count < 0.85 * total:
                split = "val"
            else:
                split = "test"
            parts[split] += groups[k]
            count += len(groups[k])

        for split, items in parts.items():
            out = os.path.join(DST, split, cls)
            os.makedirs(out, exist_ok=True)
            for i, f in enumerate(items):
                ext = os.path.splitext(f)[1].lower()
                shutil.copy(f, os.path.join(out, f"{cls[:3].lower()}_{i:04d}{ext}"))

        print(cls, "| images:", total, "| groups:", len(groups),
              "->", {k: len(v) for k, v in parts.items()})


if __name__ == "__main__":
    main()
