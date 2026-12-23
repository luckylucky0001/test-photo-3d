"""Two real, lived-in apartments (HoloLens 2 point clouds per room, reference BIM): outline step and home assembly on real data.

    envs/detect/bin/python scripts/hl2_reference.py        # once: IFC -> data/hl2_apartments/<C|D>/reference.json
    envs/plan/bin/python scripts/eval_hl2.py --plot out.png

Data: HoloLens 2 apartment scans, CC BY 4.0, doi 10.5281/zenodo.24345251. No photos, so no reconstruction and no recognition here:
this isolates "point cloud -> plan" on real furnished rooms. One rigid transform per apartment maps the scan to the BIM.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.plan_metrics import score  # noqa: E402
from deploy.floorplan import Params, floor_plan  # noqa: E402
from deploy.homeplan import home_plan  # noqa: E402

D = ROOT / "data/hl2_apartments"


def outline_points(polys, step=0.03):
    out = []
    for p in polys:
        r = Polygon(p).exterior
        out.append(np.array([r.interpolate(x).coords[0] for x in np.arange(0, r.length, step)]))
    return out


def fit(pred, true):
    """Rigid transform (rooms are matched by name): yaw in 5 deg steps, then robust refinement."""
    cp, ct = np.array([Polygon(p).centroid.coords[0] for p in pred]), np.array([Polygon(p).centroid.coords[0] for p in true])
    A, T = outline_points(pred), [cKDTree(q) for q in outline_points(true)]

    def move(x, p):
        c, s = np.cos(x[0]), np.sin(x[0])
        return p @ np.array([[c, s], [-s, c]]) + x[1:]

    def res(x):
        return np.concatenate([t.query(move(x, a))[0] for a, t in zip(A, T)])

    best = None
    for yaw in np.radians(np.arange(0, 360, 15)):
        x = np.r_[yaw, 0, 0]
        x[1:] = ct.mean(0) - move(x, cp).mean(0)
        e = np.median(np.linalg.norm(move(x, cp) - ct, axis=1))
        if best is None or e < best[0]:
            best = (e, x)
    x = least_squares(res, best[1], loss="soft_l1", f_scale=0.05).x
    return lambda p: move(x, np.asarray(p, float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--no-normals", action="store_true")
    ap.add_argument("--plot")
    ap.add_argument("--out")
    a = ap.parse_args()
    P = Params(**{k: float(v) for k, v in (x.split("=") for x in a.set)})
    allr, homes = [], []
    for h in "CD":
        ref = json.loads((D / h / "reference.json").read_text())
        rooms, true, sec = [], [], 0.0
        for s in ref["spaces"]:
            v = PlyData.read(str(D / h / f"{s['name']}.ply"))["vertex"].data
            X, N = np.stack([v["x"], v["y"], v["z"]], 1).astype(float), np.stack([v["nx"], v["ny"], v["nz"]], 1).astype(float)
            c = np.median(X, 0)
            N *= np.sign(np.median(((c - X) * N).sum(1)))  # towards the inside
            t = time.time()
            r = floor_plan(X, None if a.no_normals else N, P=P)
            sec += time.time() - t
            rooms.append(dict(name=s["name"], polygon=r["polygon"], openings=[], ceiling_height_m=r["ceiling_height_m"], xy=X[::9, :2])), true.append(np.array(s["polygon"]))
        H = home_plan(rooms)
        for lab, polys in (("rooms", [np.array(r["polygon"]) for r in rooms]), ("home", [np.array(r["polygon"]) for r in H["rooms"]])):
            f = fit(polys, true)
            sc = [score(f(p), t) for p, t in zip(polys, true)]
            if lab == "home":
                homes.append((h, H, f, true, rooms, sc))
            m = lambda k: float(np.mean([s[k] for s in sc]))  # noqa: E731
            print(f"{h} {lab:5s} rooms {len(sc)} IoU {m('iou'):.3f} min {min(s['iou'] for s in sc):.3f} area {sum(Polygon(p).area for p in polys) / sum(Polygon(t).area for t in true) - 1:+.1%} "
                  f"@5 {m('b_f1_5'):.2f} @10 {m('b_f1_10'):.2f} med {100 * np.median([s['b_med'] for s in sc]):.1f} cm  cpu {sec:.1f} s")
        for s, r, t in zip(ref["spaces"], sc, true):
            allr.append(dict(home=h, room=s["name"], corners=len(t), **{k: float(v) for k, v in r.items() if np.isscalar(v)}))
            if r["iou"] < 0.93:
                print(f"    {s['name']} corners {len(t)} -> {r['n_pred']} IoU {r['iou']:.3f} area {r['area_err']:+.1%} med {100 * r['b_med']:.1f} cm")
    print(f"ALL {len(allr)} rooms IoU {np.mean([r['iou'] for r in allr]):.3f}/{np.median([r['iou'] for r in allr]):.3f} @10 {np.mean([r['b_f1_10'] for r in allr]):.3f} med {100 * np.median([r['b_med'] for r in allr]):.1f} cm")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"rooms": allr, "homes": [{"home": h, "rooms": [dict(name=r["name"], pred=f(p["polygon"]).tolist(), true=t.tolist()) for r, p, t in zip(rm, H["rooms"], tr)]} for h, H, f, tr, rm, _ in homes]}, default=float))
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(22, 13))
        for x, (h, H, f, true, rooms, sc) in zip(ax, homes):
            for w in H["walls"]:
                x.fill(*f(w["outer"]).T, color=".3", lw=0)
                for q in w["holes"]:
                    x.fill(*f(q).T, color="w", lw=0)
            for r, p, t, s in zip(rooms, H["rooms"], true, sc):
                x.fill(*f(p["polygon"]).T, color="#eef3fa", lw=0)
                x.plot(*f(r["xy"]).T, ",", color=".6")
                x.plot(*np.vstack([t, t[:1]]).T, color="#1a9641", lw=1.5)
                c = Polygon(t).centroid
                x.text(c.x, c.y, f"{r['name']}\n{s['iou']:.2f}", ha="center", fontsize=9)
            x.set_aspect("equal"), x.axis("off")
        plt.tight_layout(), plt.savefig(a.plot, dpi=60)


if __name__ == "__main__":
    main()
