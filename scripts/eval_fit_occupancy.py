"""Does reading obstacles straight from the point cloud make the "does it fit" verdict more reliable?

SpatialLM misses many small / wall-hugging objects (cabinets, side tables, stools: F1 6-11 %), and every missed object
is free floor to the fit check, so it says "fits" too often.  Here the same fit rule (deploy/fitcheck.py) is run with
different sources of obstacles and compared with the verdict on the human layout:

  spatiallm   walls, doors, windows and objects from SpatialLM (what deploy/layout.py does)
  occupancy   walls, doors, windows from SpatialLM; obstacles = occupied floor cells of the point cloud below the
              item's height (deploy/fitcheck.occupancy_obstacles), no object recognition
  union       both kinds of obstacles
  gt_walls+occupancy  (diagnostic) human walls / doors / windows + point-cloud obstacles: how well the point cloud alone
              reproduces the human-labelled objects when the walls are perfect

and a two-opinion answer: "fits" / "doesn't fit" only when spatiallm and occupancy agree, otherwise "please check".
The occupancy parameters were picked on the first 30 scenes, so the default --start 30 reports the other 77.

Usage (spatiallm env, CPU only):
  envs/spatiallm/bin/python scripts/eval_fit_occupancy.py --pred results/spatiallm/pred_greedy --out results/fit_eval/occupancy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_fit import ITEMS, Layout, summarize  # noqa: E402

from deploy.fitcheck import fit_check, occupancy_obstacles  # noqa: E402


def load_xyz(path):
    v = PlyData.read(str(path))["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)


def verdicts(summary, xyz, use_objects, use_occupancy):
    s = dict(summary, objects=summary["objects"] if use_objects else [])
    out = {}
    for name, (L, W, H) in ITEMS.items():
        extra = occupancy_obstacles(xyz, summary["walls"], H) if use_occupancy else None
        r = fit_check(s, L, W, H, extra_obstacles=extra)
        out[name] = {"fits": r["any_wall_fits"], "max_free_run_m": r["max_free_run_m"]}
    return out


def score(gt, pred, scenes):
    v, tot = {"items": {}}, dict(correct=0, major=0, fp=0, neg=0, fn=0, pos=0, err=[])
    for item in ITEMS:
        g = np.array([gt[s][item]["fits"] for s in scenes])
        p = np.array([pred[s][item]["fits"] for s in scenes])
        err = [abs(pred[s][item]["max_free_run_m"] - gt[s][item]["max_free_run_m"]) for s in scenes]
        fp, fn = int(np.sum(p & ~g)), int(np.sum(~p & g))
        tpr = float(np.mean(p[g])) if g.any() else float("nan")
        tnr = float(np.mean(~p[~g])) if (~g).any() else float("nan")
        v["items"][item] = {"accuracy": float(np.mean(p == g)), "gt_fits_rate": float(np.mean(g)),
                            "majority_baseline": float(max(np.mean(g), 1 - np.mean(g))),
                            "balanced_accuracy": float(np.nanmean([tpr, tnr])),
                            "false_fit": fp, "gt_not_fit": int(np.sum(~g)), "missed_fit": fn, "gt_fit": int(np.sum(g)),
                            "free_run_abs_err_m_median": float(np.median(err))}
        tot["correct"] += int(np.sum(p == g)); tot["major"] += int(max(np.sum(g), np.sum(~g)))
        tot["fp"] += fp; tot["neg"] += int(np.sum(~g)); tot["fn"] += fn; tot["pos"] += int(np.sum(g)); tot["err"] += err
    n = len(scenes) * len(ITEMS)
    ffr, mfr = tot["fp"] / max(tot["neg"], 1), tot["fn"] / max(tot["pos"], 1)
    v["overall"] = {"accuracy": tot["correct"] / n, "majority_baseline": tot["major"] / n,
                    "balanced_accuracy": 0.5 * ((1 - ffr) + (1 - mfr)), "false_fit_rate": ffr, "missed_fit_rate": mfr,
                    "free_run_abs_err_m_median": float(np.median(tot["err"]))}
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(ROOT / "data" / "spatiallm_testset"))
    ap.add_argument("--pred", default=str(ROOT / "results" / "spatiallm" / "pred_greedy"))
    ap.add_argument("--out", default=str(ROOT / "results" / "fit_eval" / "occupancy"))
    ap.add_argument("--start", type=int, default=30, help="skip the first N scenes (used to pick the parameters)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    T, P = Path(args.testset), Path(args.pred)
    scenes = sorted(p.stem for p in (T / "layout").glob("*.txt") if (P / p.name).exists())
    scenes = scenes[args.start:]
    if args.limit:
        scenes = scenes[: args.limit]
    names = ["spatiallm", "occupancy", "union", "gt_walls+occupancy"]
    gt, preds, used = {}, {n: {} for n in names}, []
    for i, sc in enumerate(scenes):
        try:
            g = summarize(Layout((T / "layout" / f"{sc}.txt").read_text()))
            p = summarize(Layout((P / f"{sc}.txt").read_text()))
        except Exception as e:  # unparsable prediction: counted as "doesn't fit" in eval_fit, skipped here
            print(f"skip {sc}: {e!r}"[:120])
            continue
        xyz = load_xyz(T / "pcd" / f"{sc}.ply")
        gt[sc] = verdicts(g, xyz, True, False)
        preds["spatiallm"][sc] = verdicts(p, xyz, True, False)
        preds["occupancy"][sc] = verdicts(p, xyz, False, True)
        preds["union"][sc] = verdicts(p, xyz, True, True)
        preds["gt_walls+occupancy"][sc] = verdicts(g, xyz, False, True)
        used.append(sc)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(scenes)}", flush=True)

    # two opinions: confident only where SpatialLM's objects and the point cloud agree
    agree, correct, ffit, neg, mfit, pos = 0, 0, 0, 0, 0, 0
    for sc in used:
        for item in ITEMS:
            a, b, g = preds["spatiallm"][sc][item]["fits"], preds["occupancy"][sc][item]["fits"], gt[sc][item]["fits"]
            if a == b:
                agree += 1; correct += int(a == g)
                if not g:
                    neg += 1; ffit += int(a)
                else:
                    pos += 1; mfit += int(not a)
    n_all = len(used) * len(ITEMS)
    two = {"confident_share": agree / n_all, "accuracy_when_confident": correct / max(agree, 1),
           "false_fit_rate_when_confident": ffit / max(neg, 1), "missed_fit_rate_when_confident": mfit / max(pos, 1)}
    summary = {"n_scenes": len(used), "first_scene_index": args.start, "two_opinions": two, "pred_dir": str(P.relative_to(ROOT)) if P.is_relative_to(ROOT) else str(P),
               "items": {k: list(v) for k, v in ITEMS.items()},
               "variants": {n: score(gt, preds[n], used) for n in names}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(out / "per_scene.jsonl", "w") as f:
        for sc in used:
            f.write(json.dumps({"scene": sc, "gt": gt[sc], **{n: preds[n][sc] for n in names}}) + "\n")
    lines = [f"Fit check vs human layout, {len(used)} SpatialLM-Testset scenes x {len(ITEMS)} items, "
             f"obstacles from different sources\n",
             "| variant | accuracy | majority baseline | balanced acc. | false 'fits' | missed 'fits' | free-run err (m, median) |",
             "|---|---|---|---|---|---|---|"]
    for n, v in summary["variants"].items():
        o = v["overall"]
        lines.append(f"| {n} | {o['accuracy']:.1%} | {o['majority_baseline']:.1%} | {o['balanced_accuracy']:.1%} "
                     f"| {o['false_fit_rate']:.1%} | {o['missed_fit_rate']:.1%} | {o['free_run_abs_err_m_median']:.2f} |")
    lines += ["", f"Two opinions (answer only when spatiallm and occupancy agree): confident on {two['confident_share']:.1%} "
              f"of (room, item) pairs; accuracy there {two['accuracy_when_confident']:.1%}, false 'fits' there "
              f"{two['false_fit_rate_when_confident']:.1%}, missed 'fits' there {two['missed_fit_rate_when_confident']:.1%}; "
              "the rest is 'please check'."]
    lines += ["", "| variant | item | accuracy | balanced acc. | false 'fits' | missed 'fits' |", "|---|---|---|---|---|---|"]
    for n, v in summary["variants"].items():
        for item, d in v["items"].items():
            lines.append(f"| {n} | {item} | {d['accuracy']:.1%} | {d['balanced_accuracy']:.1%} "
                         f"| {d['false_fit']}/{d['gt_not_fit']} | {d['missed_fit']}/{d['gt_fit']} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
