"""How much does the photo reconstruction's overall scale error flip "does it fit?", and does a safety band help?

Simulation, CPU only: take the human-annotated SpatialLM-Testset layouts (perfect walls / doors / furniture), scale
every length in the room by a scale factor actually measured in the room-size study (results/room_size_views: 11 real
rooms vs laser, 16 or 32 photos), and rerun deploy/fitcheck.py with the furniture size unchanged.  Only the scale is
perturbed, so this isolates that one error source.

Safety band r: answer "please check" when the decisive wall's margin (free run minus furniture length + clearance,
positive or negative) is smaller than r x that wall's length (as measured in the scaled room).

  envs/spatiallm/bin/python scripts/eval_fit_scale.py
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "third_party" / "SpatialLM"))

from spatiallm import Layout  # noqa: E402

from deploy.fitcheck import decisive_margin, fit_check  # noqa: E402
from eval_fit import ITEMS, summarize  # noqa: E402

BANDS = [0.0, 0.03, 0.05, 0.10]
CLEARANCE = 0.05


def scaled(summary, s):
    out = copy.deepcopy(summary)
    for w in out["walls"]:
        w["a"] = [v * s for v in w["a"]]
        w["b"] = [v * s for v in w["b"]]
        w["length_m"] *= s
        w["height_m"] *= s
    for o in out["openings"]:
        o["center"] = [v * s for v in o["center"]]
        o["width_m"] *= s
        o["height_m"] *= s
    for o in out["objects"]:
        o["center"] = [v * s for v in o["center"]]
        o["size_m"] = [v * s for v in o["size_m"]]
    return out


def decide(summary, L, W, H):
    """-> (fits, |relative margin| of the deciding wall), the same margin fit_verdict(band=...) uses."""
    r = fit_check(summary, L, W, H, clearance=CLEARANCE)
    m = decisive_margin(r, summary, H)
    return r["any_wall_fits"], float("inf") if m is None else abs(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(ROOT / "data" / "spatiallm_testset"))
    ap.add_argument("--scales", default=str(ROOT / "results" / "room_size_views" / "summary.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "fit_eval" / "scale"))
    a = ap.parse_args()
    rows = json.loads(Path(a.scales).read_text())["rows"]
    scales = {n: [(r["room"], r["camera_scale"]) for r in rows if r["n_photos_requested"] == n] for n in (16, 32)}
    gts = sorted((Path(a.testset) / "layout").glob("*.txt"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    res = {}
    for n, facs in scales.items():
        stats = {b: dict(n=0, answered=0, wrong=0, false_fit=0, missed_fit=0, true_no=0, true_yes=0,
                         answered_no=0, answered_yes=0) for b in BANDS}
        flips = 0
        total = 0
        for g in gts:
            s0 = summarize(Layout(g.read_text()))
            truth = {k: fit_check(s0, *v, clearance=CLEARANCE)["any_wall_fits"] for k, v in ITEMS.items()}
            for _, f in facs:
                s1 = scaled(s0, f)
                for k, (L, W, H) in ITEMS.items():
                    pred, rel = decide(s1, L, W, H)
                    total += 1
                    flips += pred != truth[k]
                    for b in BANDS:
                        st = stats[b]
                        st["n"] += 1
                        if rel < b:
                            continue
                        st["answered"] += 1
                        st["wrong"] += pred != truth[k]
                        if truth[k]:
                            st["answered_yes"] += 1
                            st["missed_fit"] += not pred
                        else:
                            st["answered_no"] += 1
                            st["false_fit"] += pred
        res[n] = {"photos": n, "scale_factors": [round(f, 4) for _, f in facs], "trials": total,
                  "flip_rate": flips / total,
                  "bands": {str(b): {"answered_share": st["answered"] / st["n"],
                                     "wrong_among_answered": st["wrong"] / max(st["answered"], 1),
                                     "false_fit_rate": st["false_fit"] / max(st["answered_no"], 1),
                                     "missed_fit_rate": st["missed_fit"] / max(st["answered_yes"], 1),
                                     "flips_caught": 1 - st["wrong"] / max(flips, 1)}
                            for b, st in stats.items()}}
        print(n, "photos: flip rate", round(flips / total, 4), flush=True)

    lines = [f"Scale error only: {len(gts)} human-annotated SpatialLM-Testset rooms x {len(ITEMS)} items x 11 measured "
             "scale factors (results/room_size_views)\n",
             "| 照片 | 安全带（墙长的） | 直接回答的比例 | 回答里判错的 | 其实放不下却说放得下 | 其实放得下却说放不下 | 被拦下的翻转 |",
             "|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        for b, v in r["bands"].items():
            lines.append(f"| {n} 张 | {float(b):.0%} | {v['answered_share']:.1%} | {v['wrong_among_answered']:.2%} | "
                         f"{v['false_fit_rate']:.2%} | {v['missed_fit_rate']:.2%} | {v['flips_caught']:.0%} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
