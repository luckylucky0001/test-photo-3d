"""Field test: phone photos of a real room + a tape measure -> how far off is the pipeline?

The public benchmarks used in this repo are office buildings and DSLR photos. Before trusting the
"does it fit" answer for customers, measure 3-5 real rooms yourself:

  1. In each room take 20-30 overlapping photos with the phone's main (1x) camera, walking along the walls;
     make sure every corner and the floor-wall and wall-ceiling lines appear in some photo.
     Put them in  <field>/<room>/photos/
     Best: shoot inside an ARKit / ARCore session and also save each photo's intrinsics + metric camera pose as
     <field>/<room>/ar_cameras.json (format: top of deploy/recon.py). Without it the scale comes from the model
     alone, which was 11-16 % off on unseen rooms (docs/ARTICLE.md 4.1).
  2. With a tape or laser measure, note the room's two floor dimensions and the ceiling height in
     <field>/tape.csv   (template: docs/field_test_template.csv). Optional: one piece of furniture per row
     and whether it actually fits against some wall of the room (to check the fit verdict).
  3. Run    envs/spatiallm/bin/python scripts/field_test.py --field <field>
     and again with --model da3_large to compare the second candidate (results_da3_large.md).

For every room this runs deploy/recon.py (MapAnything-Apache by default) and deploy/layout.py (SpatialLM, greedy) once,
compares length / width / ceiling with the tape, and runs deploy/fitcheck.fit_verdict for every furniture row
(furniture boxes and point cloud as two opinions: fits / does not fit / please check) to compare with reality.
Results: <field>/results.md and <field>/results.json (results_<model>.* for a non-default --model).
The tables in results.md and on screen are in English; add --lang zh for Chinese.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402

from deploy.fitcheck import fit_verdict  # noqa: E402

MAPA = ROOT / "envs" / "mapa" / "bin" / "python"
SLM = ROOT / "envs" / "spatiallm" / "bin" / "python"


def run(cmd, log):
    with open(log, "w") as f:
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    if r.returncode:
        sys.exit(f"failed: {' '.join(map(str, cmd))}\n  see {log}")


def num(x):
    x = (x or "").strip()
    return float(x) if x else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--field", required=True, help="folder with tape.csv and one sub-folder per room")
    ap.add_argument("--max-views", type=int, default=32)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--rerun", action="store_true", help="recompute rooms that already have results")
    ap.add_argument("--model", default="mapanything_apache", help="reconstruction model, e.g. da3_large")
    ap.add_argument("--lang", default="en", choices=["en", "zh"], help="language of the results table (default: en)")
    a = ap.parse_args()
    field = Path(a.field).expanduser().resolve()
    rows = list(csv.DictReader(open(field / "tape.csv", newline="", encoding="utf-8-sig")))
    rooms = {}
    for r in rows:
        rooms.setdefault(r["room"].strip(), []).append(r)

    report = []
    for room, items in rooms.items():
        d = field / room
        sfx = "" if a.model == "mapanything_apache" else f"_{a.model}"
        photos, rec, lay = d / "photos", d / f"recon{sfx}", d / f"layout{sfx}"
        ar = d / "ar_cameras.json"
        if not photos.is_dir():
            print(f"skip {room}: no {photos}")
            continue
        tape = next((r for r in items if num(r.get("long_side_m")) and num(r.get("short_side_m"))), None)
        if tape is None:
            print(f"skip {room}: tape.csv has no long_side_m / short_side_m for it")
            continue
        furniture = [r for r in items if (r.get("item") or "").strip()]
        if a.rerun or not (rec / "points.ply").exists():
            print(f"[{room}] reconstructing ...")
            run([MAPA, "-W", "ignore", ROOT / "deploy" / "recon.py", "--images", photos, "--out", rec,
                 "--model", a.model, "--max-views", a.max_views, "--device", a.device]
                + (["--cameras", ar] if ar.exists() else []), d / f"recon{sfx}.log")
        if a.rerun or not (lay / "summary.json").exists():
            print(f"[{room}] layout ...")
            run([SLM, "-W", "ignore", ROOT / "deploy" / "layout.py", "--points", rec / "points.ply",
                 "--cameras", rec / "cameras.json", "--out", lay, "--decode", "greedy", "--device", a.device],
                d / f"layout{sfx}.log")
        s = json.loads((lay / "summary.json").read_text())
        xyz = np.asarray(o3d.io.read_point_cloud(str(lay / "points_aligned.ply")).points)
        fits = {}
        for f in furniture:
            fv = fit_verdict(s, xyz, num(f["item_l_m"]), num(f["item_w_m"]), num(f["item_h_m"]))
            fc = fv["by_furniture_boxes"]
            fits[f["item"]] = {"verdict": fv["verdict"], "predicted_fits": fc["any_wall_fits"],
                               "point_cloud_fits": fv["by_point_cloud"]["any_wall_fits"],
                               "max_free_run_m": fc["max_free_run_m"],
                               "fits_in_reality": (f.get("fits_in_reality") or "").strip().lower() in ("y", "yes", "1", "是")}
        ext = sorted(s["room_extent_m"] or [0, 0], reverse=True)
        gt = sorted([num(tape["long_side_m"]), num(tape["short_side_m"])], reverse=True)
        ceil_gt = num(tape.get("ceiling_m"))
        report.append({
            "room": room, "tape": {"long_m": gt[0], "short_m": gt[1], "ceiling_m": ceil_gt},
            "pipeline": {"long_m": ext[0], "short_m": ext[1], "ceiling_m": s["ceiling_height_m"]},
            "err_cm": {"long": round((ext[0] - gt[0]) * 100, 1), "short": round((ext[1] - gt[1]) * 100, 1),
                       "ceiling": None if ceil_gt is None or s["ceiling_height_m"] is None
                       else round((s["ceiling_height_m"] - ceil_gt) * 100, 1)},
            "fit": fits,
        })

    sfx = "" if a.model == "mapanything_apache" else f"_{a.model}"
    (field / f"results{sfx}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    zh = a.lang == "zh"
    L = ["| 房间 | 卷尺 长×宽 (m) | 流水线 长×宽 (m) | 长边误差 | 短边误差 | 层高误差 |" if zh else
         "| Room | Tape L × W (m) | Pipeline L × W (m) | Long side error | Short side error | Ceiling height error |",
         "|---|---|---|---|---|---|"]
    for r in report:
        e = r["err_cm"]
        L.append(f"| {r['room']} | {r['tape']['long_m']:.2f} × {r['tape']['short_m']:.2f} "
                 f"| {r['pipeline']['long_m']:.2f} × {r['pipeline']['short_m']:.2f} "
                 f"| {e['long']:+.0f} cm | {e['short']:+.0f} cm | "
                 f"{'—' if e['ceiling'] is None else format(e['ceiling'], '+.0f') + ' cm'} |")
    fit_rows = [(r["room"], k, v) for r in report for k, v in r["fit"].items()]
    if fit_rows:
        L += ["", "| 房间 | 家具 | 实际放得下 | 流水线判断 | 只看家具框 | 只看点云 | 最长空位 (m) |" if zh else
              "| Room | Furniture | Fits in reality | Pipeline verdict | Furniture boxes only | Point cloud only | "
              "Longest free run (m) |",
              "|---|---|---|---|---|---|---|"]
        word = ({"fits": "放得下", "does_not_fit": "放不下", "please_check": "请人工确认"} if zh else
                {"fits": "fits", "does_not_fit": "does not fit", "please_check": "please check"})
        yes, no = ("是", "否") if zh else ("yes", "no")
        for room, k, v in fit_rows:
            truth = "fits" if v["fits_in_reality"] else "does_not_fit"
            ok = "" if v["verdict"] == "please_check" else " ✅" if v["verdict"] == truth else " ❌"
            L.append(f"| {room} | {k} | {yes if v['fits_in_reality'] else no} | {word[v['verdict']]}{ok} "
                     f"| {word['fits' if v['predicted_fits'] else 'does_not_fit']} "
                     f"| {word['fits' if v['point_cloud_fits'] else 'does_not_fit']} | {v['max_free_run_m']:.2f} |")
    (field / f"results{sfx}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
