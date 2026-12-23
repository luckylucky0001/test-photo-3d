"""Real photos at phone field of view: crop the ultra-wide ScanNet++ photos to 67 deg (phone main camera) and put the
cameras into a gravity-aligned frame, like an AR session delivers them. Local evaluation only (dataset terms).

    envs/mapa/bin/python scripts/laser_phone_crops.py --n 20     -> data/laser_phone/<scene>/{photos/, ar.json}, jobs file
    ... --upright --tilt 16     phone held upright, aimed 16 deg down and up in turn (the lens is turned virtually: these photos
                                are wide enough for that) -> data/laser_phone_upright, outputs/plan/laser_phone_upright
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--fov", type=float, default=67.0)
ap.add_argument("--jobs", type=Path, default=ROOT / "outputs/plan/jobs_laser_phone.json")
ap.add_argument("--upright", action="store_true")
ap.add_argument("--tilt", type=float, default=0.0)
a = ap.parse_args()
kind = "laser_phone_upright" if a.upright else "laser_phone"
a.jobs = a.jobs if not a.upright else a.jobs.with_name("jobs_laser_phone_upright.json")
jobs = []
for f in sorted((ROOT / "data/laser_plans").glob("*.json")):
    s = f.stem
    ref, cams = json.loads(f.read_text()), json.loads((ROOT / f"data/ar_cameras/scannetppv2_{s}.json").read_text())
    names = [n for n in cams if (ROOT / f"data/mapa_bench/scannetppv2/{s}/images/{n}").exists()]
    T = np.eye(4)
    T[:3, :3], T[2, 3] = np.array(ref["R"]), ref["tz"]
    M = np.stack([T @ np.array(cams[n]["cam2world"]) for n in names])
    feat = np.c_[M[:, :3, 3] / 1.5, M[:, :3, 2] / 0.6]  # spread over positions and viewing directions
    level = np.abs(M[:, 2, 2]) < 0.45  # phones are held roughly level
    pick = [int(np.flatnonzero(level)[0])] if level.any() else [0]
    d = np.linalg.norm(feat - feat[pick[0]], axis=1)
    while len(pick) < min(a.n, len(names)):
        i = int(np.argmax(np.where(level, d, -1)))
        if d[i] <= 0:
            break
        pick.append(i)
        d = np.minimum(d, np.linalg.norm(feat - feat[i], axis=1))
    out = ROOT / "data" / kind / s
    (out / "photos").mkdir(parents=True, exist_ok=True)
    ar = {}
    for i in sorted(pick):
        n, K = names[i], np.array(cams[names[i]]["K"])
        im = Image.open(ROOT / f"data/mapa_bench/scannetppv2/{s}/images/{n}").convert("RGB")
        if a.upright:
            import cv2

            f, W, H = 384 / np.tan(np.radians(a.fov / 2)), 576, 768
            t = np.radians(a.tilt * (1 if len(ar) % 2 else -1))  # turn about the camera's x axis; positive looks up
            Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
            Kn = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
            Hm = K @ Rx @ np.linalg.inv(Kn)  # pixel of the new photo -> pixel of the wide photo
            c = Hm @ np.array([[0, W, 0, W], [0, 0, H, H], [1, 1, 1, 1.0]])
            c = c[:2] / c[2]
            assert c.min() > -2 and c[0].max() < im.width + 2 and c[1].max() < im.height + 2, (s, c)
            I = cv2.GaussianBlur(np.array(im), (0, 0), 0.8) if K[0, 0] > 1.5 * f else np.array(im)
            Image.fromarray(cv2.warpPerspective(I, Hm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)).save(out / "photos" / n, quality=95)
            N = M[i].copy()
            N[:3, :3] = M[i][:3, :3] @ Rx
            ar[n] = dict(K=Kn.tolist(), cam2world=N.tolist(), width=W, height=H)
            continue
        w = 2 * K[0, 0] * np.tan(np.radians(a.fov / 2))
        h = 0.75 * w
        x, y = int(round(K[0, 2] - w / 2)), int(round(K[1, 2] - h / 2))
        w, h = int(round(w)), int(round(h))
        im.crop((x, y, x + w, y + h)).resize((768, 576), Image.LANCZOS).save(out / "photos" / n, quality=95)
        k = 768 / w
        ar[n] = dict(K=[[K[0, 0] * k, 0, (K[0, 2] - x) * k], [0, K[1, 1] * 576 / h, (K[1, 2] - y) * 576 / h], [0, 0, 1]], cam2world=M[i].tolist(), width=768, height=576)
    (out / "ar.json").write_text(json.dumps(ar))
    print(s, len(names), "photos ->", len(ar), "camera height", np.round(np.median(M[pick, 2, 3]), 2))
    jobs.append(dict(images=str(out / "photos"), out=str(ROOT / f"outputs/plan/{kind}/{s}/ar"), views=32, cameras=str(out / "ar.json")))
a.jobs.write_text(json.dumps(jobs))
