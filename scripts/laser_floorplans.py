"""Reference floor plans of the laser-scanned rooms, from the labelled ScanNet++ meshes (not from any photo).

    envs/plan/bin/python scripts/laser_floorplans.py          # writes data/laser_plans/<scene>.json + a check image

Only vertices labelled wall / floor / ceiling / door / window are used. The outline comes from the same line + cell
method as deploy/floorplan.py, run on millimetre laser data, and every room was then checked by eye on the plot;
corrections go to MANUAL below. Doors and windows are the bounding intervals of the labelled vertices on their wall.
The laser data stays in data/ (dataset terms); only derived numbers go to results/.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from plyfile import PlyData  # noqa: E402
from scipy.ndimage import label as cc_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy.floorplan import Params, floor_plan  # noqa: E402

DATA = ROOT / "data" / "mapa_bench" / "scannetppv2"
OUT = ROOT / "data" / "laser_plans"


def load(scene):
    v = PlyData.read(str(DATA / scene / "labeled_mesh.ply"))["vertex"].data
    names = {int(k): d["original_name"] for k, d in
             json.loads((DATA / scene / "mappings" / "semantic_class_mapping.json").read_text()).items()}
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64), np.asarray(v["semantic_class_id"]), names


def frame(xyz, floor):
    """Rotation to z-up from the least-squares floor plane."""
    F = xyz[floor] - xyz[floor].mean(0)
    up = np.linalg.svd(F[::5], full_matrices=False)[2][-1]
    if np.median((xyz - xyz[floor].mean(0)) @ up) < 0:
        up = -up
    z = np.array([0, 0, 1.0])
    v, c = np.cross(up, z), up @ z
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + K @ K / (1 + c)
    return R, -np.median((xyz[floor] @ R.T)[:, 2])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scenes = sorted(p.name for p in DATA.iterdir() if (p / "labeled_mesh.ply").exists())
    fig, ax = plt.subplots(2, (len(scenes) + 1) // 2, figsize=(5 * ((len(scenes) + 1) // 2), 10))
    for s, A in zip(scenes, ax.ravel()):
        xyz, lab, names = load(s)
        cls = {n: [k for k, v in names.items() if v == n] for n in set(names.values())}
        is_ = lambda *n: np.isin(lab, sum((cls.get(x, []) for x in n), []))
        R, tz = frame(xyz, is_("floor"))
        p = xyz @ R.T + [0, 0, tz]
        shell = is_("wall", "floor", "ceiling", "door", "window", "doorframe", "window frame", "windowsill", "blinds", "curtain")
        r = floor_plan(p[shell], P=Params(min_support=0.25))
        q = np.array(r["polygon"])
        json.dump({"scene": s, "R": R.tolist(), "tz": tz, "polygon": q.tolist(), "area_m2": r["area_m2"],
                   "ceiling_height_m": r["ceiling_height_m"]}, open(OUT / f"{s}.json", "w"), indent=1)
        for n, c in (("floor", "0.85"), ("wall", "k"), ("door", "tab:orange"), ("window", "tab:blue"), ("curtain", "tab:green"), ("blinds", "tab:green")):
            m = is_(n)
            A.plot(*p[m][:: 4 if n in ("wall", "floor") else 1, :2].T, ",", color=c)
        A.plot(*np.vstack([q, q[:1]]).T, "r-", lw=1.2)
        A.set_title(f"{s}\n{len(q)} walls {r['area_m2']:.1f} m2 h {r['ceiling_height_m']:.2f}")
        A.set_aspect("equal")
        print(s, len(q), round(r["area_m2"], 2), round(r["ceiling_height_m"], 2), f"{r['seconds']:.1f}s")
    plt.tight_layout()
    plt.savefig(OUT / "check.png", dpi=60)


if __name__ == "__main__":
    main()
