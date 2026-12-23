"""Floor plans of the simulated homes (exact truth): per room outline, photos -> MapAnything-Apache -> deploy/floorplan.py.

    envs/plan/bin/python scripts/eval_floorplan_sim.py --split dev --tag ar [--set k=v] [--plot x.png] [--repose 1]

The prediction is carried into the truth frame with the camera centres only (rigid: no scaling, no fitting to walls).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.plan_metrics import score, summary  # noqa: E402
from deploy.floorplan import Params, floor_plan, load_views  # noqa: E402
from deploy.fuse import fuse  # noqa: E402
from scripts.eval_floorplan_laser import carry, rigid  # noqa: E402

RUNS, HOMES, PLANS = ROOT / "outputs/plan/sim", ROOT / "data/sim/homes", ROOT / "data/sim/plans"
KEYS = ("iou", "area_err", "b_f1_5", "b_f1_10", "b_f1_20", "b_med", "corner_f1_10", "corner_f1_20", "seconds")


def truth_from(home, npz):
    """4x4 reconstruction world -> true plan frame, from this room's camera centres."""
    d = np.load(npz)
    T = json.loads((HOMES / home / "ar_true.json").read_text())
    dst = np.stack([np.array(T[n]["cam2world"])[:3, 3] for n in d["names"]])
    R, t = rigid(d["cam2world"][:, :3, 3], dst)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def one(job):
    home, room, tag, params, repose = job
    f = RUNS / home / room / tag / "views.npz"
    if not f.exists():
        return None
    plan = json.loads((PLANS / f"{home}.json").read_text())
    gt = np.array(plan["rooms"][int(room[4:])]["polygon"])
    ar = json.loads((HOMES / home / f"{tag}.json").read_text()) if repose and tag != "photos" else None
    t = time.time()
    if repose == 2:
        X, N, C, V, _, cams = fuse(f, ar)
        T = np.eye(4)
    else:
        X, N, C, V, T = load_views(f, ar=ar)
    fuse_s = time.time() - t
    r = floor_plan(X, N, C, V, P=Params(**params))
    if ar is not None:  # cameras are the AR cameras now
        tr = json.loads((HOMES / home / "ar_true.json").read_text())
        names = [str(n) for n in np.load(f)["names"]]
        R, t = rigid(np.stack([np.array(ar[n]["cam2world"])[:3, 3] for n in names]), np.stack([np.array(tr[n]["cam2world"])[:3, 3] for n in names]))
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R, t
    else:
        M = truth_from(home, f)
    q = carry(r["polygon"], T, M)
    cloud = carry(X[::20, :2], T, M)
    s = score(q, gt, cloud)
    s["seconds"], s["ceiling_err"] = r["seconds"] + fuse_s, r["ceiling_height_m"] - plan["height"]
    return {"home": home, "room": room, "type": plan["rooms"][int(room[4:])]["type"], "score": s, "pred": np.asarray(q).tolist(), "gt": gt.tolist(), "cloud": cloud.tolist()}


def _init(runs):
    global RUNS
    RUNS = ROOT / runs


def jobs(split, tag, params, repose, only=None):
    out = []
    for h in sorted(HOMES.iterdir()):
        if (split != "all" and f"_{split}_" not in h.name) or (only and h.name not in only) or not (h / "scene.json").exists():
            continue
        out += [(h.name, r.name, tag, params, repose) for r in sorted(h.iterdir()) if r.is_dir()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="ar")
    ap.add_argument("--repose", type=int, default=2, help="0 model poses, 1 every photo's points at its AR pose, 2 deploy/fuse.py")
    ap.add_argument("--only")
    ap.add_argument("--runs", default="outputs/plan/sim")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--plot")
    ap.add_argument("--out")
    ap.add_argument("-q", action="store_true")
    a = ap.parse_args()
    global RUNS
    RUNS = ROOT / a.runs
    params = {k: float(v) for k, v in (x.split("=") for x in a.set)}
    with ProcessPoolExecutor(5, initializer=_init, initargs=(a.runs,)) as ex:
        rows = [r for r in ex.map(one, jobs(a.split, a.tag, params, a.repose, a.only and a.only.split(","))) if r]
    for r in rows if not a.q else []:
        s = r["score"]
        print(f"{r['home']}/{r['room']} {r['type'][:22]:22s} walls {s['n_pred']:2d}/{s['n_gt']:2d} IoU {s['iou']:.3f} area {s['area_err']:+.1%} bF1@5 {s['b_f1_5']:.2f} "
              f"@10 {s['b_f1_10']:.2f} @20 {s['b_f1_20']:.2f} med {s['b_med'] * 100:.1f} cm corner@10 {s['corner_f1_10']:.2f} ceil {s['ceiling_err'] * 100:+.0f} cm {s['seconds']:.1f}s")
    s = summary([r["score"] for r in rows], KEYS)
    print(a.split, a.tag, f"repose={a.repose} n={len(rows)}", " ".join(f"{k} {v.get('mean', v.get('abs_mean')):.3f}/{v.get('median', v.get('abs_median')):.3f}" for k, v in s.items() if k != "n"))
    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        nc = min(6, len(rows))
        nr = -(-len(rows) // nc)
        fig, ax = plt.subplots(nr, nc, figsize=(5 * nc, 5 * nr), squeeze=False)
        for A in ax.ravel()[len(rows):]:
            A.axis("off")
        for A, r in zip(ax.ravel(), rows):
            A.plot(*np.array(r["cloud"]).T, ",", color="0.6")
            for q, col in ((r["gt"], "tab:green"), (r["pred"], "tab:red")):
                q = np.array(q).reshape(-1, 2)
                if len(q):
                    A.plot(*np.vstack([q, q[:1]]).T, color=col, lw=2)
            A.set_aspect("equal")
            A.set_title(f"{r['home']}/{r['room'][4:]} IoU {r['score']['iou']:.2f} med {r['score']['b_med'] * 100:.1f}")
        plt.tight_layout()
        plt.savefig(a.plot, dpi=50)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        for r in rows:
            r.pop("cloud")
        Path(a.out).write_text(json.dumps({"split": a.split, "tag": a.tag, "repose": a.repose, "params": params, "summary": s, "rooms": rows}, indent=1))


if __name__ == "__main__":
    main()
