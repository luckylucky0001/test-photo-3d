"""Room outline from a point cloud: our geometric method vs SpatialLM on the 107 hand-annotated rooms.

    envs/plan/bin/python scripts/eval_floorplan.py --split dev      # the 30 rooms used while developing
    envs/plan/bin/python scripts/eval_floorplan.py --split test     # the other 77

The annotations also contain areas that were never filmed, so absolute numbers have a ceiling for every method;
*_seen metrics only use reference walls that have points nearby.
"""

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiPolygon
from shapely.ops import polygonize, unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.plan_metrics import score, summary  # noqa: E402
from deploy.floorplan import Params, floor_plan, load_ply, simplify_ring  # noqa: E402

DATA = ROOT / "data" / "spatiallm_testset"
WALL = re.compile(r"^wall_\d+=Wall\(([^)]*)\)", re.M)


def outline(layout_txt, ext=0.0):
    """Outer polygon of the walls in a SpatialLM layout file (reference or prediction)."""
    segs = []
    for a in WALL.findall(Path(layout_txt).read_text()):
        v = [float(x) for x in a.split(",")]
        a, b = np.array(v[:2]), np.array(v[3:5])
        L = np.linalg.norm(b - a)
        if L > 1e-3:
            e = (b - a) / L * ext
            segs.append(LineString([np.round(a - e, 3), np.round(b + e, 3)]))
    faces = [p for p in polygonize(unary_union(segs)) if p.area > 0.2] if segs else []
    if not faces:
        if ext < 0.3 and segs:
            return outline(layout_txt, ext + 0.05)
        return np.zeros((0, 2))
    u = unary_union(faces)
    u = max(u.geoms, key=lambda g: g.area) if isinstance(u, MultiPolygon) else u
    return simplify_ring(np.array(u.exterior.coords)[:-1])


def scenes(split):
    ids = [l.split(",")[0] for l in (DATA / "test.csv").read_text().splitlines()[1:] if l]
    dev = [l.split(",")[0] for l in (ROOT / "results/spatiallm/test_subset30.csv").read_text().splitlines()[1:] if l]
    return {"dev": dev, "test": [i for i in ids if i not in dev], "all": ids}[split]


def one(job):
    sid, params, spatiallm_dir = job
    gt = outline(DATA / "layout" / f"{sid}.txt")
    xyz, _ = load_ply(DATA / "pcd" / f"{sid}.ply")
    r = floor_plan(xyz, P=Params(**params))
    sub = xyz[::20, :2]
    ours = score(np.array(r["polygon"]).reshape(-1, 2), gt, sub)
    ours["seconds"] = r["seconds"]
    ref = score(outline(Path(spatiallm_dir) / f"{sid}.txt"), gt, sub)
    return {"scene": sid, "ours": ours, "spatiallm": ref, "polygon": r["polygon"], "gt": gt.tolist()}


def show(name, rows):
    s = summary(rows)
    g = lambda k, f="median": s[k][f] if k in s else float("nan")
    print(f"{name:10s} n={s['n']:3d} IoU mean {g('iou', 'mean'):.3f} med {g('iou'):.3f} | area err med {g('area_err', 'abs_median'):.1%} | "
          f"bF1@10 {g('b_f1_10', 'mean'):.3f} @20 {g('b_f1_20', 'mean'):.3f} | seen @10 {g('b_f1_seen_10', 'mean'):.3f} "
          f"@20 {g('b_f1_seen_20', 'mean'):.3f} | dist med {g('b_med') * 100:.1f} cm seen {g('b_med_seen') * 100:.1f} | "
          f"cornerF1@20 {g('corner_f1_20', 'mean'):.3f}")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--spatiallm", default=str(ROOT / "results/spatiallm/pred_greedy"))
    ap.add_argument("--out")
    ap.add_argument("--set", nargs="*", default=[], help="parameter overrides, e.g. beta=0.4")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    params = {k: float(v) for k, v in (x.split("=") for x in a.set)}
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(one, [(s, params, a.spatiallm) for s in scenes(a.split)]))
    if a.v:
        for r in rows:
            o, q = r["ours"], r["spatiallm"]
            print(f"{r['scene']} gt {o['n_gt']:2d} walls | ours {o['n_pred']:2d} IoU {o['iou']:.2f} bF1@20 {o['b_f1_20']:.2f} "
                  f"{o['seconds']:.1f}s | SpatialLM {q['n_pred']:2d} IoU {q['iou']:.2f} bF1@20 {q['b_f1_20']:.2f} | seen {o.get('seen', 0):.2f}")
    res = {"split": a.split, "params": params}
    for lo, hi, tag in ((0, 99, "all"), (0, 4, "4 walls"), (5, 10, "5-10 walls"), (11, 99, "11+ walls")):
        sel = [r for r in rows if lo <= r["ours"]["n_gt"] <= hi]
        if sel:
            print(f"-- {tag}")
            res[tag] = {"ours": show("ours", [r["ours"] for r in sel]), "spatiallm": show("SpatialLM", [r["spatiallm"] for r in sel])}
    res["seconds_median"] = float(np.median([r["ours"]["seconds"] for r in rows]))
    print(f"ours: median {res['seconds_median']:.2f} s per room on CPU")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({**res, "rooms": rows}, indent=1))


if __name__ == "__main__":
    main()
