"""
Helpers to mark obstacles on a footpath photo with red boxes.

The boxes come from our own detector (trained on photos we labeled ourselves,
one class: "obstruction"). The training photos were resized to 512 x 512, so the
photo is resized the same way before the detector looks at it, and the boxes are
scaled back to the original photo size.

Pedestrians were not labeled as obstructions, so the detector does not box them.
"""
from collections import Counter

from PIL import ImageDraw

IMG_SIZE = 512   # same size as the training photos
CONF = 0.30      # minimum confidence. Raise it for fewer boxes, lower it for more.
LABEL = "obstruction"


def detect_obstacles(model, img, conf=CONF):
    """Run the detector on a PIL image. Returns a list of {"box", "label", "conf"}."""
    width, height = img.size
    small = img.resize((IMG_SIZE, IMG_SIZE))
    result = model.predict(small, imgsz=IMG_SIZE, conf=conf, verbose=False)[0]

    scale_x = width / IMG_SIZE
    scale_y = height / IMG_SIZE
    found = []
    for b in result.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        found.append(
            {
                "box": (x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y),
                "label": LABEL,
                "conf": float(b.conf[0]),
            }
        )
    return found


def draw_boxes(img, obstacles):
    """Return a copy of the image with a red box and a label on every obstacle."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    width = max(2, out.width // 200)
    for o in obstacles:
        x1, y1, x2, y2 = o["box"]
        text = f'{o["label"]} {o["conf"]:.0%}'
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=width)
        draw.rectangle([x1, y1, x1 + 7 * len(text) + 6, y1 + 14], fill=(255, 0, 0))
        draw.text((x1 + 3, y1 + 2), text, fill=(255, 255, 255))
    return out


def summary(obstacles):
    """Short text like '3 x obstruction'."""
    counts = Counter(o["label"] for o in obstacles)
    return ", ".join(f"{n} x {name}" for name, n in counts.items())
