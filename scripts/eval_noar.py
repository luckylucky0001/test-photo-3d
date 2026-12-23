"""Phones without AR: photos + focal length (EXIF) only, scale from the model or from a ceiling height the user types in.

    envs/mapa/bin/python scripts/recon_batch.py --jobs jobs.json      # jobs with "poses": false -> outputs/plan/sim_noar
    envs/plan/bin/python scripts/eval_noar.py --detector claude-haiku-5-5

Per room, simulated homes. Every room is laid on the true plan with its own camera centres (rotation + translation only), so
the numbers compare with the "own" columns of scripts/eval_rooms.py. The typed ceiling height has 1.5 cm error (1 sigma, assumption).
"""

import argparse
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_rooms as E  # noqa: E402
from bench.plan_metrics import score  # noqa: E402
from deploy.floorplan import load_views  # noqa: E402
from deploy.roomplan import room_plan  # noqa: E402


def one(job):
    h, r, runs, boxes = job
    f = ROOT / runs / h / r / "ar/views.npz"
    ar, true = (json.loads((E.HOMES / h / n).read_text()) for n in ("ar.json", "ar_true.json"))
    plan = json.loads((E.PLANS / f"{h}.json").read_text())
    d = np.load(f)
    names = [str(n) for n in d["names"]]
    T = load_views(f)[4]  # gravity and floor from the cloud itself
    cams = {n: {"K": ar[n]["K"], "cam2world": (T @ d["cam2world"][i]).tolist()} for i, n in enumerate(names)}
    p = room_plan(f, cams, boxes, 768)
    if len(p["polygon"]) < 3:
        return None
    gt, ct = np.array(plan["rooms"][int(r[4:])]["polygon"]), np.stack([true[n]["cam2world"] for n in names])[:, :2, 3]
    q, c = np.array(p["polygon"]), np.array(p["cams"])[:, :2, 3]
    typed = plan["height"] + np.random.default_rng(zlib.crc32(f"{h}/{r}".encode())).normal(0, 0.015)
    k_cam = np.linalg.norm(ct - ct.mean(0)) / np.linalg.norm(c - c.mean(0))
    out = {"room": f"{h}/{r}", "ceiling_seen": bool(p["ceiling_seen"]), "h_est": p["ceiling_height_m"], "h_true": plan["height"]}
    for name, k in (("model", 1.0), ("ceiling", typed / p["ceiling_height_m"]), ("cameras", k_cam)):
        R, t = E.rigid2(k * c, ct)
        s = score(k * q @ R.T + t, gt)
        out[name] = {"scale": float(k), **{x: float(s[x]) for x in ("iou", "area_err", "b_f1_10", "b_med")}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    E.options(ap)
    ap.set_defaults(runs="outputs/plan/sim_noar")
    a = ap.parse_args()
    rl = E.rooms_of(a)
    det = E.recognise(a, rl)
    with ProcessPoolExecutor(5) as ex:
        res = [r for r in ex.map(one, [(h, r, a.runs, det[h, r]["boxes"]) for h, r in rl]) if r]
    seen = [r for r in res if r["ceiling_seen"]]
    for lab, rs in (("all rooms", res), ("ceiling in the photos", seen)):
        for k in ("model", "ceiling", "cameras"):
            g = lambda x: np.array([r[k][x] for r in rs])  # noqa: E731
            print(f"{lab} n={len(rs)} scale from {k:8s} IoU {g('iou').mean():.3f}/{np.median(g('iou')):.3f} |area| {np.abs(g('area_err')).mean():.1%} worst {np.abs(g('area_err')).max():.0%} @10 {g('b_f1_10').mean():.3f} med {100 * np.median(g('b_med')):.1f} cm")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
