"""Finish the photo composites rendered by viewer/composite.html.

Inside the sofa's mask (slightly grown and feathered) the render gets a light blur and film grain, so the
sofa matches the photo's sharpness and noise; outside the mask the photo is untouched.

Input  (OUT_DIR, from viewer/serve_local.py):  f_<color>.png for green / caramel / oat, and f_mask.png
Output (viewer/img/):  photo-after-<color>.jpg

Usage: envs/mapa/bin/python scripts/finish_composites.py OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
BLUR_SIGMA, GRAIN_SIGMA = 0.7, 2.2


def main(out_dir: Path):
    mask = Image.open(out_dir / "f_mask.png").convert("L").point(lambda v: 255 if v > 128 else 0)
    mask = mask.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5))
    m = (np.asarray(mask).astype(float) / 255.0)[..., None]
    rng = np.random.default_rng(0)
    for color in ("green", "caramel", "oat"):
        im = Image.open(out_dir / f"f_{color}.png").convert("RGB")
        a = np.asarray(im).astype(float)
        soft = np.asarray(im.filter(ImageFilter.GaussianBlur(BLUR_SIGMA))).astype(float)
        grain = rng.normal(0, GRAIN_SIGMA, a.shape[:2])[..., None]
        out = a * (1 - m) + (soft + grain) * m
        dst = ROOT / "viewer/img" / f"photo-after-{color}.jpg"
        Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(dst, quality=88, optimize=True, progressive=True)
        print("wrote", dst.relative_to(ROOT))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
