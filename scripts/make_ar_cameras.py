"""Write a deploy/recon.py --cameras file from a benchmark scene's ground-truth intrinsics and metric poses.

Stands in for what a phone app would record in an ARKit / ARCore session (minus the tracker's drift), so the
room-size study can be rerun "with AR poses" (scripts/run_room_ar.sh).

  envs/mapa/bin/python scripts/make_ar_cameras.py --scene data/mapa_bench/eth3d/office --out ar_cameras.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="WAI scene folder with scene_meta.json and images/")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scene = Path(a.scene)
    meta = json.loads((scene / "scene_meta.json").read_text())
    assert meta["camera_convention"] == "opencv" and meta["scale_type"] == "metric", meta["camera_convention"]
    cams = {}
    for f in meta["frames"]:
        g = lambda k: f.get(k, meta.get(k))  # per-frame or shared intrinsics
        K = np.array([[g("fl_x"), 0, g("cx")], [0, g("fl_y"), g("cy")], [0, 0, 1]], dtype=np.float64)
        img = scene / f["file_path"]
        if not img.exists():
            continue
        W, H = Image.open(img).size
        if (W, H) != (g("w"), g("h")):  # intrinsics are given for (w, h); rescale to the stored image
            K[0] *= W / g("w")
            K[1] *= H / g("h")
        cams[img.name] = {"K": K.tolist(), "cam2world": f["transform_matrix"], "width": W, "height": H}
    Path(a.out).write_text(json.dumps(cams))
    print(f"{len(cams)} cameras -> {a.out}")


if __name__ == "__main__":
    main()
