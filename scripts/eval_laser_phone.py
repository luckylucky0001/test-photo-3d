"""Real photos cropped to a phone's field of view, laser truth: the full pipeline (padding, true rays, alignment between photos).

    envs/mapa/bin/python scripts/laser_phone_crops.py --n 20
    envs/mapa/bin/python scripts/recon_batch.py --jobs outputs/plan/jobs_laser_phone.json
    envs/plan/bin/python scripts/eval_laser_phone.py [--boxes gdino_base] [--plot out.png]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.plan_metrics import score  # noqa: E402
from deploy.floorplan import Params, floor_plan, load_views  # noqa: E402
from deploy.roomplan import room_plan  # noqa: E402


def one(job):
    scene, a = job
    f = ROOT / a.runs / scene / "ar/views.npz"
    if not f.exists():
        return None
    ref, ar = json.loads((ROOT / f"data/laser_plans/{scene}.json").read_text()), json.loads((ROOT / a.data / scene / "ar.json").read_text())
    P = Params(**{k: float(v) for k, v in (x.split("=") for x in a.set)})
    if a.no_fuse:  # the model's own rays, only re-posed: what we had before
        X, N, C, V, T = load_views(f, ar=ar)
        r = floor_plan(X, N, C, V, P=P)
        r["polygon"] = (np.array(r["polygon"]) + 0).tolist()
    else:
        b = json.loads((ROOT / f"outputs/plan/boxes/{a.prefix}_{a.boxes}/{scene}.json").read_text())["boxes"] if a.boxes else ()
        r = room_plan(f, ar, b, next(iter(ar.values()))["width"], P, floor_z=None if a.no_floor else 0.015 * np.random.default_rng(int(scene, 16) % 2**31).normal())
    s = score(np.array(r["polygon"]).reshape(-1, 2), np.array(ref["polygon"]))
    s["ceil"] = r["ceiling_height_m"] - ref["ceiling_height_m"]
    return scene, {k: float(v) for k, v in s.items() if np.isscalar(v)}, r["polygon"], ref["polygon"], r.get("openings", [])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="outputs/plan/laser_phone")
    ap.add_argument("--data", default="data/laser_phone")
    ap.add_argument("--boxes")
    ap.add_argument("--prefix", default="laser")
    ap.add_argument("--no-fuse", action="store_true")
    ap.add_argument("--no-floor", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--plot")
    ap.add_argument("--out")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    scenes = [p.stem for p in sorted((ROOT / "data/laser_plans").glob("*.json"))]
    with ProcessPoolExecutor(5) as ex:
        res = [r for r in ex.map(one, [(s, a) for s in scenes]) if r]
    if a.v:
        for s, m, *_ in res:
            print(f"{s} walls {m['n_pred']:.0f}/{m['n_gt']:.0f} IoU {m['iou']:.3f} area {m['area_err']:+.1%} @5 {m['b_f1_5']:.2f} @10 {m['b_f1_10']:.2f} med {100 * m['b_med']:.1f} cm ceil {100 * m['ceil']:+.0f} cm")
    f = lambda k, g=np.mean: g([m[k] for _, m, *_ in res])  # noqa: E731
    print(f"n={len(res)} IoU {f('iou'):.3f}/{f('iou', np.median):.3f} |area| {np.mean([abs(m['area_err']) for _, m, *_ in res]):.1%} @5 {f('b_f1_5'):.3f} @10 {f('b_f1_10'):.3f} med {100 * f('b_med', np.median):.1f} cm |ceil| {100 * np.median([abs(m['ceil']) for _, m, *_ in res]):.0f} cm")
    if a.out:
        Path(a.out).write_text(json.dumps([dict(scene=s, **m) for s, m, *_ in res], indent=1))
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 5, figsize=(25, 10))
        for x, (s, m, p, g, ops) in zip(ax.flat, res):
            for q, c in ((g, "#1a9641"), (p, "#d7191c")):
                q = np.array(q)
                x.plot(*np.vstack([q, q[:1]]).T, color=c, lw=2)
            x.set_title(f"{s} {m['iou']:.2f} {100 * m['b_med']:.1f} cm"), x.set_aspect("equal")
        plt.tight_layout(), plt.savefig(a.plot, dpi=45)


if __name__ == "__main__":
    main()
