import os
import shutil
import random
from PIL import Image

SRC = "/content/drive/MyDrive/Chattogram_WalkSafe/FootpathVision"
DST = "/content/dataset_final"
CLASSES = ["Encroached", "Unencroached"]
EXTS = (".jpg", ".jpeg", ".png")

random.seed(42)


def list_images(folder):
    out = []
    for root, _, names in os.walk(folder):
        for n in names:
            if n.lower().endswith(EXTS):
                out.append(os.path.join(root, n))
    return sorted(out)


def is_ok(path):
    try:
        Image.open(path).verify()
        return True
    except Exception:
        return False
