"""
Create "NotFootpath" example images (photos that are NOT a footpath).

This script downloads flower photos (Flowers102) and saves them to Google Drive.
Also add your own photos to the same folder: laptop, desk, room, plants,
a road without a footpath, buildings, sky, vehicles, and so on.
Use photos without people's faces.

Run in Colab after mounting Google Drive:
    python src/make_negatives.py
"""
import os
import random

from torchvision import datasets

OUT = "/content/drive/MyDrive/Chattogram_WalkSafe/FootpathVision/NotFootpath"
N_FLOWERS = 150
MAX_SIDE = 640

random.seed(42)
os.makedirs(OUT, exist_ok=True)

ds = datasets.Flowers102(root="/content/tv", split="train", download=True)
chosen = random.sample(range(len(ds)), min(N_FLOWERS, len(ds)))

for n, i in enumerate(chosen):
    img, _ = ds[i]
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    img.save(os.path.join(OUT, f"flower_{n:04d}.jpg"), quality=90)

print("Saved", len(chosen), "flower images to", OUT)
print("Images now in the folder:", len(os.listdir(OUT)))
