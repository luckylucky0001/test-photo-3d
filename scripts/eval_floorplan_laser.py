"""Floor plan from MapAnything-Apache point clouds vs the laser-scan outline (scripts/laser_floorplans.py).

    envs/plan/bin/python scripts/eval_floorplan_laser.py --tag ar_16 [--plot check.png]

The predicted plan is carried into the laser frame with the camera poses only (rigid, never rescaled, never fitted to
the walls), so scale errors stay visible.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.plan_metrics import score, summary  # noqa: E402
from deploy.floorplan import Params, floor_plan, load_views  # noqa: E402

LASER = ROOT / "data" / "laser_plans"
RUNS = ROOT / "outputs" / "plan" / "laser"


def rigid(src, dst):
    """Best rotation + translation (no scale) mapping src to dst."""
    a, b = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - b).T @ (src - a))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, b - R @ a


def to_laser(scene, npz, ref):
    """4x4 from the reconstruction world to the z-up laser frame, from the camera centres."""
    d = np.load(npz)
    meta = json.loads((ROOT / "data/mapa_bench/scannetppv2" / scene / "scene_meta.json").read_text())
    gt = {Path(f["file_path"]).name: np.array(f["transform_matrix"], float) for f in meta["frames"]}
    src = d["cam2world"][:, :3, 3]
    dst = np.stack([gt[n][:3, 3] for n in d["names"]])
    R, t = rigid(src, dst)
    L = np.array(ref["R"])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = L @ R, L @ t + [0, 0, ref["tz"]]
    return M


def carry(polygon, T_world_to_plan, M_world_to_laser):
    """Plan coordinates (z = 0) -> laser frame."""
    q = np.asarray(polygon, float).reshape(-1, 2)
    if not len(q):
        return q
    h = np.c_[q, np.zeros(len(q)), np.ones(len(q))]
    return (h @ (M_world_to_laser @ np.linalg.inv(T_world_to_plan)).T)[:, :2]


def one(job):
    scene, tag, params = job
    ref = json.loads((LASER / f"{scene}.json").read_text())
    f = RUNS / scene / tag / "views.npz"
    if not f.exists():
        return None
    if tag.startswith("ar") and "K_true" in np.load(f).files:
        X, N, C, V, _, cams = fuse(f, json.loads((ROOT / f"data/ar_cameras/scannetppv2_{scene}.json").read_text()), z_up=np.array(ref["R"]))
        T = np.eye(4)
    else:
        X, N, C, V, T = load_views(f)
    r = floor_plan(X, N, C, V, P=Params(**params))
    M = to_laser(scene, f, ref)
    q = carry(r["polygon"], T, M)
    cloud = carry(X[::20, :2], T, M)
    s = score(q, np.array(ref["polygon"]), cloud)
    s["seconds"] = r["seconds"]
    s["ceiling_err"] = r["ceiling_height_m"] - ref["ceiling_height_m"]
    return {"scene": scene, "score": s, "pred": q.tolist(), "gt": ref["polygon"], "cloud": cloud.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ar_16")
    ap.add_argument("--plot")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out")
    a = ap.parse_args()
    params = {k: float(v) for k, v in (x.split("=") for x in a.set)}
    scenes = sorted(p.stem for p in LASER.glob("*.json"))
    with ProcessPoolExecutor(5) as ex:
        rows = [r for r in ex.map(one, [(s, a.tag, params) for s in scenes]) if r]
    for r in rows:
        s = r["score"]
        print(f"{r['scene']} walls {s['n_pred']:2d}/{s['n_gt']:2d} IoU {s['iou']:.3f} area {s['area_err']:+.1%} bF1@5 {s['b_f1_5']:.2f} "
              f"@10 {s['b_f1_10']:.2f} @20 {s['b_f1_20']:.2f} med {s['b_med'] * 100:.1f} cm corner@10 {s['corner_f1_10']:.2f} "
              f"ceil {s['ceiling_err'] * 100:+.0f} cm seen {s['seen']:.2f} {s['seconds']:.1f}s")
    s = summary([r["score"] for r in rows], ("iou", "area_err", "b_f1_5", "b_f1_10", "b_f1_20", "b_med", "corner_f1_10", "corner_f1_20", "seconds"))
    print(a.tag, " ".join(f"{k} {v.get('mean', v.get('abs_mean')):.3f}/{v.get('median', v.get('abs_median')):.3f}" for k, v in s.items() if k != "n"))
    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 5, figsize=(25, 10))
        for A, r in zip(ax.ravel(), rows):
            c = np.array(r["cloud"])
            A.plot(*c.T, ",", color="0.6")
            for q, col, lab in ((r["gt"], "tab:green", "laser"), (r["pred"], "tab:red", "photos")):
                q = np.array(q).reshape(-1, 2)
                if len(q):
                    A.plot(*np.vstack([q, q[:1]]).T, color=col, lw=2, label=lab)
            A.set_aspect("equal")
            A.set_title(f"{r['scene']} IoU {r['score']['iou']:.2f} med {r['score']['b_med'] * 100:.1f} cm")
        ax[0, 0].legend()
        plt.tight_layout()
        plt.savefig(a.plot, dpi=50)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        for r in rows:
            r.pop("cloud")
        Path(a.out).write_text(json.dumps({"tag": a.tag, "params": params, "summary": s, "rooms": rows}, indent=1))


if __name__ == "__main__":
    main()
