"""How reliable is "does this furniture fit?" when the room layout comes from SpatialLM instead of a human?

Ground truth = deploy/fitcheck.py run on the human-annotated SpatialLM-Testset layouts.
Prediction   = the same check run on SpatialLM's predicted layout of the same point cloud.
Compared per (scene, furniture item) on the room-level answer "fits against at least one wall", plus the longest free
wall run (m), floor area and ceiling height.

Variants: one dir = one decoding run; several dirs joined with "+" = majority vote (ties -> "does not fit",
free run / area = median).

  envs/spatiallm/bin/python scripts/eval_fit.py --variant sample=results/spatiallm/pred \
      --variant greedy=results/spatiallm/pred_greedy \
      --variant vote5=results/spatiallm/pred+results/spatiallm/pred_seed1+...  --out results/fit_eval
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "SpatialLM"))

from spatiallm import Layout  # noqa: E402

from deploy.fitcheck import fit_check, floor_polygon  # noqa: E402

# L along the wall x W deep x H high (m); a bed goes headboard-to-wall
ITEMS = {
    "sofa_3seat": (2.0, 0.9, 0.85),
    "double_bed": (1.8, 2.1, 0.5),
    "wardrobe": (1.2, 0.6, 2.0),
    "desk": (1.2, 0.6, 0.75),
    "bookcase": (0.8, 0.35, 1.8),
}


def summarize(layout):  # same fields as deploy/layout.summarize, without importing open3d / torch
    walls = [{"id": w.id, "a": [w.ax, w.ay], "b": [w.bx, w.by], "length_m": float(np.hypot(w.bx - w.ax, w.by - w.ay)),
              "height_m": float(w.height)} for w in layout.walls]
    openings = [{"type": k, "wall_id": d.wall_id, "center": [d.position_x, d.position_y, d.position_z],
                 "width_m": float(d.width), "height_m": float(d.height)}
                for k, items in (("door", layout.doors), ("window", layout.windows)) for d in items]
    objects = [{"class": b.class_name, "center": [b.position_x, b.position_y, b.position_z],
                "size_m": [float(b.scale_x), float(b.scale_y), float(b.scale_z)], "yaw_rad": float(b.angle_z)}
               for b in layout.bboxes]
    return {"walls": walls, "openings": openings, "objects": objects}


def analyse(path):
    try:
        s = summarize(Layout(Path(path).read_text()))
    except Exception as e:  # unparsable prediction
        return {"error": repr(e)[:200]}
    fl = floor_polygon(s["walls"])
    out = {"floor_area_m2": float(fl.area) if fl is not None else 0.0,
           "ceiling_m": max((w["height_m"] for w in s["walls"]), default=0.0),
           "n_walls": len(s["walls"]), "n_doors": sum(o["type"] == "door" for o in s["openings"]),
           "n_objects": len(s["objects"]), "items": {}}
    for name, (L, W, H) in ITEMS.items():
        r = fit_check(s, L, W, H)
        out["items"][name] = {"fits": r["any_wall_fits"], "max_free_run_m": r["max_free_run_m"]}
    return out


def combine(runs):
    ok = [r for r in runs if "error" not in r]
    if not ok:
        return {"error": "all runs failed"}
    out = {k: float(np.median([r[k] for r in ok])) for k in ("floor_area_m2", "ceiling_m")}
    out["items"] = {}
    for name in ITEMS:
        votes = [r["items"][name]["fits"] for r in ok]
        out["items"][name] = {"fits": sum(votes) > len(votes) / 2,
                              "max_free_run_m": float(np.median([r["items"][name]["max_free_run_m"] for r in ok])),
                              "agree": len(set(votes)) == 1}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(ROOT / "data" / "spatiallm_testset"))
    ap.add_argument("--variant", action="append", required=True, help="name=dir[+dir...]")
    ap.add_argument("--out", default=str(ROOT / "results" / "fit_eval"))
    args = ap.parse_args()
    variants = {}
    for v in args.variant:
        name, dirs = v.split("=", 1)
        variants[name] = [Path(d) for d in dirs.split("+")]
    # common scene set = scenes every variant has every run for
    scenes = sorted(p.stem for p in (Path(args.testset) / "layout").glob("*.txt"))
    common = [s for s in scenes if all((d / f"{s}.txt").exists() for ds in variants.values() for d in ds)]
    print(f"{len(common)} scenes common to all variants")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    gt = {s: analyse(Path(args.testset) / "layout" / f"{s}.txt") for s in common}
    per_scene, summary = [], {"n_scenes": len(common), "items": {k: list(v) for k, v in ITEMS.items()}, "variants": {}}
    preds = {name: {s: combine([analyse(d / f"{s}.txt") for d in ds]) if len(ds) > 1 else analyse(ds[0] / f"{s}.txt")
                    for s in common} for name, ds in variants.items()}
    for s in common:
        per_scene.append({"scene": s, "gt": gt[s], **{n: preds[n][s] for n in variants}})

    for name, ds in variants.items():
        P = preds[name]
        failed = [s for s in common if "error" in P[s]]
        ok = [s for s in common if "error" not in P[s] and "error" not in gt[s]]
        area_rel = [abs(P[s]["floor_area_m2"] - gt[s]["floor_area_m2"]) / max(gt[s]["floor_area_m2"], 1e-6) for s in ok]
        ceil_err = [abs(P[s]["ceiling_m"] - gt[s]["ceiling_m"]) for s in ok]
        v = {"runs": len(ds), "n_failed": len(failed), "floor_area_rel_err_median": float(np.median(area_rel)),
             "ceiling_abs_err_m_median": float(np.median(ceil_err)), "items": {}}
        all_correct, all_fp, all_neg, all_fn, all_pos, all_err, all_major = 0, 0, 0, 0, 0, [], 0
        for item in ITEMS:
            g = np.array([gt[s]["items"][item]["fits"] for s in common])
            p = np.array([("error" not in P[s]) and P[s]["items"][item]["fits"] for s in common])
            err = [abs(P[s]["items"][item]["max_free_run_m"] - gt[s]["items"][item]["max_free_run_m"]) for s in ok]
            fp, fn = int(np.sum(p & ~g)), int(np.sum(~p & g))
            tpr = float(np.mean(p[g])) if g.any() else float("nan")
            tnr = float(np.mean(~p[~g])) if (~g).any() else float("nan")
            v["items"][item] = {"accuracy": float(np.mean(p == g)), "gt_fits_rate": float(np.mean(g)),
                                # always answering this item's most common true verdict
                                "majority_baseline": float(max(np.mean(g), 1 - np.mean(g))),
                                "balanced_accuracy": float(np.nanmean([tpr, tnr])),
                                "false_fit": fp, "gt_not_fit": int(np.sum(~g)), "missed_fit": fn, "gt_fit": int(np.sum(g)),
                                "free_run_abs_err_m_median": float(np.median(err))}
            if len(ds) > 1:
                v["items"][item]["runs_disagree_rate"] = float(np.mean(
                    [not P[s]["items"][item]["agree"] for s in ok]))
            all_major += int(max(np.sum(g), np.sum(~g)))
            all_correct += int(np.sum(p == g)); all_fp += fp; all_neg += int(np.sum(~g))
            all_fn += fn; all_pos += int(np.sum(g)); all_err += err
        n = len(common) * len(ITEMS)
        v["overall"] = {"accuracy": all_correct / n, "majority_baseline": all_major / n,
                        "balanced_accuracy": 0.5 * ((1 - all_fp / max(all_neg, 1)) + (1 - all_fn / max(all_pos, 1))),
                        "false_fit_rate": all_fp / max(all_neg, 1),
                        "missed_fit_rate": all_fn / max(all_pos, 1), "free_run_abs_err_m_median": float(np.median(all_err))}
        summary["variants"][name] = v

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(out_dir / "per_scene.jsonl", "w") as f:
        for r in per_scene:
            f.write(json.dumps(r) + "\n")
    lines = [f"Fit check vs human layout, {len(common)} SpatialLM-Testset scenes x {len(ITEMS)} items\n",
             "| variant | runs | accuracy | majority baseline | balanced acc. | false 'fits' | missed 'fits' "
             "| free-run err (m, median) | floor-area err | ceiling err (m) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in summary["variants"].items():
        o = v["overall"]
        lines.append(f"| {name} | {v['runs']} | {o['accuracy']:.1%} | {o['majority_baseline']:.1%} "
                     f"| {o['balanced_accuracy']:.1%} | {o['false_fit_rate']:.1%} | {o['missed_fit_rate']:.1%} "
                     f"| {o['free_run_abs_err_m_median']:.2f} | {v['floor_area_rel_err_median']:.1%} "
                     f"| {v['ceiling_abs_err_m_median']:.2f} |")
    lines.append("\nPer item (accuracy / majority baseline / balanced accuracy / false 'fits' / missed 'fits'):\n")
    lines.append("| variant | item | true 'fits' share | accuracy | majority baseline | balanced acc. | false 'fits' | missed 'fits' |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, v in summary["variants"].items():
        for item, d in v["items"].items():
            lines.append(f"| {name} | {item} | {d['gt_fits_rate']:.0%} | {d['accuracy']:.1%} | {d['majority_baseline']:.1%} "
                         f"| {d['balanced_accuracy']:.1%} | {d['false_fit']}/{d['gt_not_fit']} | {d['missed_fit']}/{d['gt_fit']} |")
    (out_dir / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
