"""
Build the static image assets of the RawSLAM project page from files in this repository.

Run from the repository root (MonoGS env: needs numpy, opencv, Pillow with WebP):

  python website/tools/prepare_assets.py [og] [thumbs]

Outputs (under website/static/images/):
  og_image.jpg                 social preview card (from the paper teaser figure)
  scenes/<scene>/thumb.webp    dataset scene cards: one ground-truth sRGB frame per scene,
                               downscaled from the full-resolution dataset frame

The videos are made by render_flythrough.py (overview viewer) and render_qualitative.py (grid).
"""

import os
import sys

import cv2
from PIL import Image

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "website", "static", "images")
DATA = os.path.join(REPO, "datasets", "rawslam")

TEASER = "RawSLAM/figures/main2.png"

# Frame index within the sequence (0 = first frame) shown on each dataset card.
THUMB_FRAMES = {
    "bottles": 1570, "boxes": 0, "cabin": 0, "candles": 0, "christmas": 1903,
    "coat_rack": 0, "coffee": 0, "kitchen": 1788, "nerdy_robot": 0, "small_city": 941,
}
THUMB_SIZE = (480, 270)


def build_og():
    teaser = Image.open(os.path.join(REPO, TEASER)).convert("RGB")
    teaser.thumbnail((1200, 675))
    teaser.save(os.path.join(OUT, "og_image.jpg"), quality=88)
    print("og_image", teaser.size)


def build_thumbs():
    for scene, idx in THUMB_FRAMES.items():
        srgb = os.path.join(DATA, scene, "sRGB")
        # Files are named by capture frame number; frame 0 of the sequence is the lowest one.
        files = sorted((f for f in os.listdir(srgb) if f.endswith(".png")), key=lambda f: int(f[:-4]))
        src = os.path.join(srgb, files[idx])
        img = cv2.cvtColor(cv2.imread(src, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, THUMB_SIZE, interpolation=cv2.INTER_AREA)
        out = os.path.join(OUT, "scenes", scene, "thumb.webp")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        Image.fromarray(img).save(out, "WEBP", quality=85, method=6)
        print("thumb", scene, "frame", idx, "->", files[idx])


if __name__ == "__main__":
    steps = sys.argv[1:] or ["og", "thumbs"]
    if "og" in steps:
        build_og()
    if "thumbs" in steps:
        build_thumbs()
