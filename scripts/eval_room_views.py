"""How many photos of a whole room? Scale and size error of the MapAnything-Apache point cloud vs the laser scan,
for 8 / 16 / 32 photos spread evenly over each room's capture (scripts/run_room_views.sh).

Per room and photo count:
  camera scale  predicted / true size from similarity-aligning the predicted camera centres to the true ones
  size error    long / short side of the gravity + Manhattan aligned photo cloud vs the laser scan
                (same extent definition as scripts/eval_room_size.py)

  envs/spatiallm/bin/python scripts/eval_room_views.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import open3d as o3d  # noqa: E402

from deploy.layout import align_point_cloud  # noqa: E402
from eval_room_size import camera_scale, cloud_dims, gt_eth3d, gt_scannetpp  # noqa: E402

OUT = ROOT / "results" / "room_size_views"
SIXTEEN = ROOT / "results" / "room_size"


def main():
    runs = {16: {d.name: d for d in SIXTEEN.glob("*_*") if (d / "recon" / "cameras.json").exists()}}
    for vd in sorted(OUT.glob("*v")):
        n = int(vd.name[:-1])
        runs[n] = {d.name: d for d in vd.glob("*_*") if (d / "recon" / "cameras.json").exists()}
    gts, rows = {}, []
    for n in sorted(runs):
        for room, d in sorted(runs[n].items()):
            ds, scene = room.split("_", 1)
            if room not in gts:
                gts[room] = gt_scannetpp(scene) if ds == "scannetppv2" else gt_eth3d(scene)
            gt = gts[room]
            aligned = d / "layout" / "points_aligned.ply"
            if not aligned.exists():
                aligned = d / "recon" / "points_aligned.ply"
                if not aligned.exists():
                    pcd = o3d.io.read_point_cloud(str(d / "recon" / "points.ply"))
                    pcd, _ = align_point_cloud(pcd, json.loads((d / "recon" / "cameras.json").read_text()))
                    o3d.io.write_point_cloud(str(aligned), pcd)
            p = cloud_dims(aligned)
            rel = [p["extent_m"][i] / gt["extent_m"][i] - 1 for i in range(2)]
            meta = json.loads((d / "recon" / "meta.json").read_text())
            rows.append({"room": room, "n_photos_requested": n, "n_photos": meta.get("num_images"),
                         "camera_scale": camera_scale(d, ds, scene), "size_rel_err": rel,
                         "size_abs_err_m": [p["extent_m"][i] - gt["extent_m"][i] for i in range(2)],
                         "inference_s": meta.get("inference_s")})
    summ = {}
    for n in sorted(runs):
        R = [r for r in rows if r["n_photos_requested"] == n]
        cs = np.abs(np.array([r["camera_scale"] for r in R if r["camera_scale"]]) - 1)
        se = np.abs(np.array([r["size_abs_err_m"] for r in R])).ravel()
        sr = np.abs(np.array([r["size_rel_err"] for r in R])).ravel()
        summ[n] = {"rooms": len(R), "camera_scale_err_median": float(np.median(cs)), "camera_scale_err_max": float(cs.max()),
                   "rooms_scale_within_3pct": float(np.mean(cs <= 0.03)), "side_err_m_median": float(np.median(se)),
                   "side_rel_err_median": float(np.median(sr)), "side_err_m_max": float(se.max()),
                   "inference_s_median": float(np.median([r["inference_s"] for r in R if r["inference_s"]]))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    L = ["| photos | rooms | scale error median | scale error max | rooms within 3 % | side error median | side error max | inference |",
         "|---|---|---|---|---|---|---|---|"]
    for n, s in summ.items():
        L.append(f"| {n} | {s['rooms']} | {s['camera_scale_err_median']:.1%} | {s['camera_scale_err_max']:.1%} | "
                 f"{s['rooms_scale_within_3pct']:.0%} | {s['side_err_m_median'] * 100:.1f} cm ({s['side_rel_err_median']:.1%}) | "
                 f"{s['side_err_m_max'] * 100:.0f} cm | {s['inference_s_median']:.1f} s |")
    L += ["", "| room | " + " | ".join(f"{n} photos: scale" for n in sorted(runs)) + " |",
          "|---|" + "---|" * len(runs)]
    for room in sorted(gts):
        cells = []
        for n in sorted(runs):
            r = next((r for r in rows if r["room"] == room and r["n_photos_requested"] == n), None)
            cells.append("—" if r is None or r["camera_scale"] is None else f"{r['camera_scale']:.3f}")
        L.append(f"| {room} | " + " | ".join(cells) + " |")
    (OUT / "table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
