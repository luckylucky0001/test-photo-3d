"""One room: views.npz (deploy/recon.py) + AR cameras + recognised boxes -> outline with doors and windows."""

import json
import time

import numpy as np

from deploy.floorplan import floor_plan
from deploy.fuse import fuse
from deploy.openings import Views, frames, inner, lift, merge, merge_frames, on_outline, point_flags


MIN_DROP = 0.6  # see deploy/fuse.py: below this the photos lost their scale


def room_plan(npz, ar, boxes=(), box_width=768, P=None, use_segs=True, use_flags=True, floor_z=None):
    """ar: {photo name: {"K", "cam2world"}}; boxes: output of a detector on photos box_width pixels wide;
    floor_z: floor height in the AR frame when the phone reports a floor plane."""
    t0 = time.time()
    X, N, C, V, _, A, s, log = fuse(npz, ar, info=True, floor_z=floor_z)
    names = [str(n) for n in np.load(npz)["names"]]
    if log["drop"] < MIN_DROP:
        return dict(polygon=[], openings=[], partitions=[], area_m2=0.0, ceiling_height_m=None, problem="too close to the walls to measure",
                    cams=A.tolist(), names=names, K=[np.asarray(ar[n]["K"], float).tolist() for n in names], total_s=time.time() - t0)
    K = [np.asarray(ar[n]["K"], float) for n in names]
    sc = 2 * K[0][0, 2] / box_width
    views = Views(npz, A, s, K) if len(boxes) else None
    obs = [o for o in frames(boxes, views, sc) if not inner(o, C)] if len(boxes) else []
    segs = merge_frames(obs)
    solid = [q for q in segs if q["votes"] >= 2 or (q["full"] and q["q"] > 0.35)]
    flags = point_flags(X, V, boxes, obs, views, sc) if len(boxes) and use_flags else None
    r = floor_plan(X, N, C, V, P=P, flags=flags, segs=solid if use_segs else ())
    if len(r["polygon"]) < 3 and flags is not None:  # a room lined with cupboards: their fronts are the walls
        r = floor_plan(X, N, C, V, P=P, segs=solid if use_segs else ())
    poly = np.array(r["polygon"])
    ops = []
    if len(poly) and len(boxes):
        ops = on_outline(segs, poly, r["floor_z"])
        have = lambda o: any(o["wall"] == k["wall"] and min(o["end"], k["end"]) - max(o["start"], k["start"]) > 0 for k in ops)  # noqa: E731
        for o in merge(lift(boxes, K, A, poly, r["floor_z"], r["ceiling_z"], scale=sc), poly):  # boxes without usable depth at the frame
            if o["kind"] != "window" and not have(o):  # a window without depth is nearly always wrong, a door is a guess
                ops.append({**o, "guess": True})
        ops = [o for o in ops if not (o["kind"] == "window" and o.get("flat"))]  # pictures and mirrors
    if len(poly) < 3:
        r["problem"] = "no closed outline found"
    r.update(openings=ops, cams=A.tolist(), names=names, K=[k.tolist() for k in K], total_s=time.time() - t0)
    return r


if __name__ == "__main__":
    import sys

    r = room_plan(sys.argv[1], json.load(open(sys.argv[2])), json.load(open(sys.argv[3])) if len(sys.argv) > 3 else ())
    print(json.dumps({k: r[k] for k in ("polygon", "openings", "area_m2", "ceiling_height_m", "total_s")}, indent=1, default=float))
