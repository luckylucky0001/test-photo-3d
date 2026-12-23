"""Simulated homes, room by room: photos -> outline, doors and windows, compared with the exact plan.

    envs/plan/bin/python scripts/eval_rooms.py --split dev --detector claude-haiku-5-5 --effort low --group 1

Recognition runs next to the reconstruction (same photos), its boxes then support the outline. One rigid transform per home
(from the camera centres) maps the phone's AR frame to the true plan, so tracking drift inside a home counts as error.
An opening is right when its centre is within 30 cm of the true one and the type matches (door / passage count as one type).
Boxes are cached in outputs/plan/boxes, so scoring again costs nothing; --detector none uses geometry only.
"""

import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import LineString, Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.plan_metrics import score  # noqa: E402
from deploy.floorplan import Params  # noqa: E402
from deploy.openings import detect_claude, segments  # noqa: E402
from deploy.roomplan import room_plan  # noqa: E402

HOMES, PLANS = ROOT / os.environ.get("SIM_HOMES", "data/sim/homes"), ROOT / "data/sim/plans"
BOXES, ROOMS = ROOT / "outputs/plan/boxes", ROOT / "outputs/plan/rooms"


def truth(plan, i):
    """True openings of space i as segments on its outline."""
    P = Polygon(plan["rooms"][i]["polygon"])
    c = np.array(P.exterior.coords)
    out = []
    for kind, key in (("door", "doors"), ("window", "windows")):
        for o in plan[key]:
            q = Polygon(o["polygon"])
            best = None
            for a, b in zip(c[:-1], c[1:]):
                L = np.linalg.norm(b - a)
                if L < 0.3:
                    continue
                n = (b - a) / L
                e = LineString([a, b])
                if e.distance(q) > 0.12:
                    continue
                r = np.array(q.minimum_rotated_rectangle.exterior.coords)[:4]
                t = (r - a) @ n
                lo, hi = max(t.min(), 0), min(t.max(), L)
                d = [r[1] - r[0], r[2] - r[1]]
                u = max(d, key=np.linalg.norm)
                if abs(u @ n) / np.linalg.norm(u) < 0.9 or hi - lo < 0.35:
                    continue
                if best is None or hi - lo > best[0]:
                    best = (hi - lo, a + n * lo, a + n * hi)
            if best:
                out.append({"kind": kind, "p0": best[1].tolist(), "p1": best[2].tolist(), "width": float(best[0]), "type": o.get("type", "WINDOW")})
    return out


def rigid2(a, b):
    """Rotation + translation taking a onto b (least squares, no scale)."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = Vt.T @ np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, cb - R @ ca


def one(job):
    home, room, tag, runs, boxes, size, kw, params, dst = job
    ar = json.loads((HOMES / home / f"{tag}.json").read_text())
    if kw.pop("floor", True):  # floor plane that the phone detects in this room, simulated with 1.5 cm error (assumption)
        true = json.loads((HOMES / home / ("ar_true.json" if tag == "ar" else f"{tag}.json")).read_text())
        drift = np.median([ar[n]["cam2world"][2][3] - true[n]["cam2world"][2][3] for n in ar if n.startswith("r" + room[4:] + "_")])
        kw["floor_z"] = float(drift + np.random.default_rng(zlib.crc32(f"{home}/{room}".encode())).normal(0, 0.015))
    size = size or 2 * next(ar[n]["K"][0][2] for n in ar if n.startswith("r" + room[4:] + "_"))  # boxes in pixels of the photo itself
    r = room_plan(ROOT / runs / home / room / tag / "views.npz", ar, boxes, size, Params(**params), **kw)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(r, default=float))
    return r


def photos(home, room, names, size=None):
    ims = [Image.open(HOMES / home / room / n).convert("RGB") for n in names]
    return [im.resize((size, round(im.height * size / im.width))) for im in ims] if size and size != ims[0].width else ims


def match(pred, gt, tol=0.30):
    """Greedy one-to-one matching on the distance between centres."""
    c = lambda s: (np.array(s["p0"]) + np.array(s["p1"])) / 2  # noqa: E731
    same = lambda a, b: (a == "window") == (b == "window")  # noqa: E731
    cand = sorted((np.linalg.norm(c(p) - c(g)), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt) if same(p["kind"], g["kind"]))
    ui, uj, m = set(), set(), []
    for d, i, j in cand:
        if d < tol and i not in ui and j not in uj:
            ui.add(i), uj.add(j), m.append((i, j, d))
    return m


def key_of(a):
    other = "" if HOMES.name == "homes" else f"@{HOMES.name}"  # other photos of the same homes must not reuse their boxes
    return other_key(a) + other


def other_key(a):
    return a.detector if not a.detector.startswith("claude") else f"{a.detector}_{a.effort}_{a.size}" + (f"_g{a.group}" if a.group else "")


def rooms_of(a):
    """Rooms of the split that were reconstructed; stops when some were not, because leaving them out would flatter the result."""
    every, have = rooms_in(a, False), rooms_in(a, True)
    gone = [f"{h}/{r}" for h, r in every if (h, r) not in set(have)]
    if gone:
        print(f"{len(gone)} of {len(every)} rooms have no reconstruction: {', '.join(gone[:8])}")
        if not a.allow_missing:
            raise SystemExit("run scripts/recon_batch.py first, or --allow-missing to score only the rest")
    return have


def rooms_in(a, done):
    return [(h.name, r.name) for h in sorted(HOMES.iterdir()) if (h / "scene.json").exists() and (a.split == "all" or f"_{a.split}_" in h.name)
            and (not a.only or any(h.name.startswith(x) for x in a.only.split(","))) for r in sorted(h.iterdir())
            if r.is_dir() and (not done or (ROOT / a.runs / h.name / r.name / a.tag / "views.npz").exists())]


def options(ap):
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="ar")
    ap.add_argument("--detector", default="claude-haiku-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--group", type=int, default=1, help="photos per Claude call (0 = whole room in one call)")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--only", help="comma separated prefixes of home names")
    ap.add_argument("--runs", default="outputs/plan/sim")
    ap.add_argument("--no-segs", action="store_true")
    ap.add_argument("--no-flags", action="store_true")
    ap.add_argument("--no-floor", action="store_true", help="do not use the floor plane of the AR session")
    ap.add_argument("--name", default="", help="suffix of the result folder")
    ap.add_argument("--set", nargs="*", default=[], help="floor plan parameters, e.g. alpha=2")
    ap.add_argument("--allow-missing", action="store_true", help="score although some rooms were not reconstructed")
    ap.add_argument("--out")


def recognise(a, rooms):
    """Boxes of all rooms (cached)."""
    key = key_of(a)
    (BOXES / key).mkdir(parents=True, exist_ok=True)

    def f(hr):
        if a.detector == "none":
            return {"boxes": [], "info": {}}
        c = BOXES / key / f"{hr[0]}_{hr[1]}.json"
        if c.exists():
            d = json.loads(c.read_text())
            n = len(np.load(ROOT / a.runs / hr[0] / hr[1] / a.tag / "views.npz")["names"])
            if d["info"].get("photos", n) != n:
                raise SystemExit(f"{c} was made from {d['info']['photos']} photos, this run has {n}")
            return d
        if not a.detector.startswith("claude"):
            raise SystemExit(f"no boxes for {hr}: run scripts/detect_local.py first")
        names = [str(n) for n in np.load(ROOT / a.runs / hr[0] / hr[1] / a.tag / "views.npz")["names"]]
        b, info = detect_claude(photos(*hr, names, a.size), a.detector, a.effort, group=a.group)
        if info.get("failed"):
            print(f"{hr}: {info['failed']} calls failed, result not cached")
            return {"boxes": b, "info": info}
        c.write_text(json.dumps({"boxes": b, "info": info}))
        return {"boxes": b, "info": info}

    with ThreadPoolExecutor(3) as ex:
        return dict(zip(rooms, ex.map(f, rooms)))


def process(a, rooms, det):
    key = key_of(a) + a.name
    params = {k: float(v) for k, v in (x.split("=") for x in a.set)}
    jobs = [(h, r, a.tag, a.runs, det[h, r]["boxes"], a.size if a.detector.startswith("claude") else None, dict(use_segs=not a.no_segs, use_flags=not a.no_flags, floor=not a.no_floor), params, ROOMS / key / f"{h}_{r}.json") for h, r in rooms]
    with ProcessPoolExecutor(5) as ex:
        return dict(zip(rooms, ex.map(one, jobs)))


def home_frames(rooms, res, tag="ar"):
    """home -> rigid transform AR frame -> true plan."""
    out = {}
    for h in {h for h, _ in rooms}:
        true = json.loads((HOMES / h / ("ar_true.json" if tag == "ar" else f"{tag}.json")).read_text())
        rs = [res[k] for k in rooms if k[0] == h]
        out[h] = rigid2(np.concatenate([np.array(r["cams"])[:, :2, 3] for r in rs]),
                        np.concatenate([np.array([true[n]["cam2world"] for n in r["names"]])[:, :2, 3] for r in rs]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options(ap)
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--plot")
    a = ap.parse_args()
    rooms = rooms_of(a)
    det = recognise(a, rooms)
    res = process(a, rooms, det)
    T = home_frames(rooms, res, a.tag)
    tot = {k: [0, 0, 0] for k in ("door", "window")}
    werr, cerr, rows, geo = [], [], [], []
    for hr in rooms:
        r, (R, t) = res[hr], T[hr[0]]
        plan = json.loads((PLANS / f"{hr[0]}.json").read_text())
        i = int(hr[1][4:])
        gt, gp = truth(plan, i), np.array(plan["rooms"][i]["polygon"])
        poly = np.array(r["polygon"]).reshape(-1, 2)
        if len(poly) < 3:
            poly = np.array([[0, 0], [0.02, 0], [0, 0.02]])  # no outline found: overlap 0
        G = poly @ R.T + t
        s = {k: float(v) for k, v in score(G, gp).items() if np.isscalar(v)}
        true = json.loads((HOMES / hr[0] / ("ar_true.json" if a.tag == "ar" else f"{a.tag}.json")).read_text())  # the room on its own, without its position in the home
        R1, t1 = rigid2(np.array(r["cams"])[:, :2, 3], np.array([true[n]["cam2world"] for n in r["names"]])[:, :2, 3])
        s.update({f"own_{k}": float(v) for k, v in score(poly @ R1.T + t1, gp).items() if np.isscalar(v)})
        geo.append(s)
        pr = segments(r["openings"], G) if r["openings"] else []
        m = match(pr, gt)
        for k in tot:
            tot[k][0] += sum((gt[j]["kind"] == "window") == (k == "window") for _, j, _ in m)
            tot[k][1] += sum((p["kind"] == "window") == (k == "window") for p in pr)
            tot[k][2] += sum((g["kind"] == "window") == (k == "window") for g in gt)
        werr += [abs(pr[x]["width"] - gt[j]["width"]) for x, j, _ in m]
        cerr += [x for _, _, x in m]
        rows.append({"home": hr[0], "room": hr[1], "type": plan["rooms"][i]["type"], "score": s, "pred": pr, "gt": gt, "info": det[hr]["info"], "polygon": G.tolist(), "true": gp.tolist(), "cpu_s": r["total_s"]})
        if a.v:
            miss = [f"{g['kind'][0]}{g['width']:.2f}" for j, g in enumerate(gt) if j not in {x[1] for x in m}]
            extra = [f"{p['kind'][0]}{p['width']:.2f}v{p['votes']}" for x, p in enumerate(pr) if x not in {y[0] for y in m}]
            print(f"{hr[0]}/{hr[1]} {plan['rooms'][i]['type'][:16]:16s} {len(gp):2d} corners IoU {s['iou']:.3f} own {s['own_iou']:.3f} area {s['area_err']:+.1%} @10 {s['b_f1_10']:.2f} med {100 * s['b_med']:.1f} | openings {len(m)}/{len(gt)} missed {miss} extra {extra}")
    n = max(len(rooms), 1)
    f = lambda k: float(np.mean([g[k] for g in geo]))  # noqa: E731
    info = [det[r]["info"] for r in rooms]
    out = {"key": key_of(a) + a.name, "split": a.split, "rooms": len(rooms), "iou": f("iou"), "iou_median": float(np.median([g["iou"] for g in geo])), "area_err": float(np.mean([abs(g["area_err"]) for g in geo])),
           "b_f1_5": f("b_f1_5"), "b_f1_10": f("b_f1_10"), "b_med": float(np.median([g["b_med"] for g in geo])), "own_iou": f("own_iou"), "own_b_f1_10": f("own_b_f1_10"), "own_b_med": float(np.median([g["own_b_med"] for g in geo])), "usd_per_room": sum(i.get("usd", 0) for i in info) / n,
           "api_s_median": float(np.median([i.get("sec", 0) for i in info])), "api_s_p90": float(np.percentile([i.get("sec", 0) for i in info], 90)), "cpu_s_median": float(np.median([r["cpu_s"] for r in rows]))}
    for k, (x, p, g) in tot.items():
        out[k] = {"precision": x / max(p, 1), "recall": x / max(g, 1), "f1": 2 * x / max(p + g, 1), "n": g}
    out["width_err_cm"], out["centre_err_cm"] = 100 * float(np.median(werr or [9])), 100 * float(np.median(cerr or [9]))
    print(f"{out['key']:36s} {len(rooms)} rooms IoU {out['iou']:.3f}/{out['iou_median']:.3f} area {out['area_err']:.1%} @5 {out['b_f1_5']:.3f} @10 {out['b_f1_10']:.3f} med {100 * out['b_med']:.1f} cm own IoU {out['own_iou']:.3f} @10 {out['own_b_f1_10']:.3f} med {100 * out['own_b_med']:.1f} | "
          f"door P {out['door']['precision']:.2f} R {out['door']['recall']:.2f} F1 {out['door']['f1']:.2f} win P {out['window']['precision']:.2f} R {out['window']['recall']:.2f} F1 {out['window']['f1']:.2f} "
          f"width {out['width_err_cm']:.1f} centre {out['centre_err_cm']:.1f} cm | ${out['usd_per_room']:.4f} api {out['api_s_median']:.1f}/{out['api_s_p90']:.1f} s cpu {out['cpu_s_median']:.1f} s")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({**out, "detail": rows}, default=float))
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows.sort(key=lambda r: r["score"]["iou"])
        rows = rows[:24]
        c = 6
        fig, ax = plt.subplots(-(-len(rows) // c), c, figsize=(5 * c, 5 * -(-len(rows) // c)), squeeze=False)
        for x in ax.flat:
            x.axis("off")
        for x, r in zip(ax.flat, rows):
            for q, col in ((r["true"], "#1a9641"), (r["polygon"], "#d7191c")):
                q = np.array(q)
                x.plot(*np.vstack([q, q[:1]]).T, color=col, lw=2)
            for o in r["gt"]:
                x.plot(*np.array([o["p0"], o["p1"]]).T, color="#4aa3df" if o["kind"] == "window" else "#f28e2b", lw=7, alpha=.4)
            for o in r["pred"]:
                x.plot(*np.array([o["p0"], o["p1"]]).T, color="#1f5f8b" if o["kind"] == "window" else "#b35c00", lw=2.5)
            x.set_title(f"{r['home']}/{r['room']} {r['score']['iou']:.2f}")
            x.set_aspect("equal")
        plt.tight_layout()
        plt.savefig(a.plot, dpi=45)


if __name__ == "__main__":
    main()
