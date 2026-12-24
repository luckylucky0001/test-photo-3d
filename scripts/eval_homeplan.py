"""Whole homes: every room reconstructed on its own, then joined, compared with the exact plan. Also times the user's wait.

    envs/plan/bin/python scripts/eval_homeplan.py --split dev --detector claude-haiku-5-5 --effort medium --group 1 --plot out.png

One rigid transform per home (from the camera centres) brings the phone's AR frame onto the true plan; rooms are not
aligned one by one, so errors in their relative position count.
Wait model: photos are taken at --shot seconds each plus --walk seconds between rooms; a room is processed as soon as it is
complete, or group by group (one GPU, first come first served; recognition by API runs in parallel, a local detector shares the GPU); the wait is the time from the last photo to the plan.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.plan_metrics import score  # noqa: E402
from deploy.homeplan import home_plan  # noqa: E402
from scripts.eval_rooms import HOMES, PLANS, key_of, match, options, process, recognise, rigid2, rooms_of  # noqa: E402


def true_doors(plan, shot):
    out = []
    P = {i: Polygon(plan["rooms"][i]["polygon"]) for i in range(len(plan["rooms"]))}
    for d in plan["doors"]:
        q = Polygon(d["polygon"])
        near = sorted((P[i].distance(q), i) for i in P)
        r = [i for x, i in near if x < 0.12][:2]
        out.append(dict(rooms=tuple(sorted(r)), c=np.array(q.centroid.coords[0]), known=all(i in shot for i in r) and len(r) == 2))
    return out


def wait(rooms, shot, walk, per_room_extra, workers=1):
    """Seconds between the last photo and the finished plan. rooms: [{"chunks": [[photos, gpu_s], ...], "cpu": s, "det": s,
    "det_on_gpu": bool}] in shooting order. A group of photos enters the GPU queue when its last photo has arrived. Recognition
    by API starts with the photos and runs elsewhere; a local detector waits for the same GPU. The outline of a room needs both."""
    t, gpu, cpu, done = 0.0, 0.0, 0.0, 0.0
    for k, r in enumerate(rooms):
        t += walk if k else 0
        n = sum(c[0] for c in r["chunks"])
        for m, g in r["chunks"]:
            t += m * shot
            gpu = max(gpu, t) + g + (r["det"] * m / n if r["det_on_gpu"] else 0)
        ready = gpu if r["det_on_gpu"] else max(gpu, t + r["det"])
        cpu = max(cpu, ready) + r["cpu"]
        done = max(done, cpu)
    return done + per_room_extra - t, t


def true_openings(plan, shot):
    """Doors of the home (one entry per door) and windows of the photographed rooms, as segments."""
    out = []
    P = [Polygon(plan["rooms"][i]["polygon"]) for i in shot]
    for kind, key in (("door", "doors"), ("window", "windows")):
        for d in plan[key]:
            q = Polygon(d["polygon"])
            if min(p.distance(q) for p in P) > 0.12:
                continue
            r = np.array(q.minimum_rotated_rectangle.exterior.coords)[:4]
            e = [(r[0] + r[3]) / 2, (r[1] + r[2]) / 2] if np.linalg.norm(r[1] - r[0]) > np.linalg.norm(r[2] - r[1]) else [(r[0] + r[1]) / 2, (r[2] + r[3]) / 2]
            out.append(dict(kind=kind, p0=e[0].tolist(), p1=e[1].tolist(), width=float(np.linalg.norm(e[1] - e[0]))))
    return out


def run(home, a, res, det):
    plan = json.loads((PLANS / f"{home}.json").read_text())
    names = sorted(r.name for r in (HOMES / home).iterdir() if r.is_dir())
    true = json.loads((HOMES / home / ("ar_true.json" if a.tag == "ar" else f"{a.tag}.json")).read_text())
    rooms, idx, cp, ct, times, lost = [], [], [], [], [], []
    for r in names:
        if (home, r) not in res:
            return None  # not reconstructed, see --allow-missing
        o = res[home, r]
        m = json.loads((ROOT / a.runs / home / r / a.tag / "meta.json").read_text())
        times.append(dict(chunks=m.get("chunks") or [[m["photos"], m["inference_s"]]], cpu=o["total_s"], det=det[home, r]["info"].get("sec", 0), det_on_gpu=not a.detector.startswith("claude")))
        if len(o["polygon"]) < 3:
            lost.append(int(r[4:]))  # photographed, but no outline: counts as a room with overlap 0 and as missing area
            continue
        cp.append(np.array(o["cams"])[:, :2, 3]), ct.append(np.array([true[n]["cam2world"] for n in o["names"]])[:, :2, 3])
        rooms.append(dict(name=r, polygon=o["polygon"], openings=o["openings"], partitions=o.get("partitions", []), ceiling_height_m=o["ceiling_height_m"], ceiling_seen=o.get("ceiling_seen", True), cameras=np.array(o["cams"])[:, :2, 3].tolist())), idx.append(int(r[4:]))
    if not rooms:
        raise SystemExit(f"{home}: no room has an outline, count this home as failed (overlap 0)")
    H = home_plan(rooms, align=not a.no_align)
    R, t = rigid2(np.concatenate(cp), np.concatenate(ct))
    G = lambda p: np.asarray(p, float) @ R.T + t  # noqa: E731
    per, off = [], []
    for k, i in enumerate(idx):
        gt = np.array(plan["rooms"][i]["polygon"])
        s = score(G(H["rooms"][k]["polygon"]), gt)
        per.append({"room": rooms[k]["name"], "type": plan["rooms"][i]["type"], "corners": len(gt), **{x: float(s[x]) for x in ("iou", "area_err", "b_f1_5", "b_f1_10", "b_f1_20", "b_med")}})
    per += [{"room": f"room{i:02d}", "type": plan["rooms"][i]["type"], "corners": len(plan["rooms"][i]["polygon"]), "iou": 0.0, "area_err": -1.0, "b_f1_5": 0.0, "b_f1_10": 0.0, "b_f1_20": 0.0, "b_med": 9.0} for i in lost]
    every = idx + lost
    ta = sum(Polygon(plan["rooms"][i]["polygon"]).area for i in every)
    td = [d for d in true_doors(plan, every) if d["known"]]
    te = {d["rooms"] for d in td}
    pe = {tuple(sorted(idx[k] for k in c)) for c in H["connections"]}
    go = true_openings(plan, every)
    po = [dict(kind=o["kind"], p0=G(np.array(o["polygon"])[[0, 3]].mean(0)).tolist(), p1=G(np.array(o["polygon"])[[1, 2]].mean(0)).tolist(), width=o["width"]) for o in H["openings"]]
    mt = match(po, go)
    cnt = {k: [sum((go[j]["kind"] == "window") == (k == "window") for _, j, _ in mt), sum((p["kind"] == "window") == (k == "window") for p in po), sum((g["kind"] == "window") == (k == "window") for g in go)] for k in ("door", "window")}
    sure = {k: [sum((go[j]["kind"] == "window") == (k == "window") and not H["openings"][i]["confirm"] for i, j, _ in mt), sum((o["kind"] == "window") == (k == "window") and not o["confirm"] for o in H["openings"])] for k in ("door", "window")}
    w, shoot = wait(times, a.shot, a.walk, H["seconds"])
    return dict(home=home, bedrooms=plan["bedrooms"], bathrooms=plan["bathrooms"], n_rooms=len(every), lost=len(lost), photos=sum(c[0] for x in times for c in x["chunks"]), area_true=ta, area_err=H["net_area_m2"] / ta - 1,
                iou_mean=float(np.mean([p["iou"] for p in per])), iou_min=min(p["iou"] for p in per), b_f1_10=float(np.mean([p["b_f1_10"] for p in per])), b_med=float(np.median([p["b_med"] for p in per])),
                conn_tp=len(te & pe), conn_pred=len(pe), conn_true=len(te), wait_s=w, shoot_s=shoot, gpu_s=sum(c[1] for x in times for c in x["chunks"]), cpu_s=sum(x["cpu"] for x in times), api_s=max(x["det"] for x in times),
                openings=cnt, sure=sure, usd=sum(det[home, x]["info"].get("usd", 0) for x in names), rooms=per, plan=H, R=R.tolist(), t=t.tolist(), idx=idx, true=[plan["rooms"][i]["polygon"] for i in every])


def draw(ax, r):
    plan = json.loads((PLANS / f"{r['home']}.json").read_text())
    R, t = np.array(r["R"]), np.array(r["t"])
    G = lambda p: np.asarray(p, float) @ R.T + t  # noqa: E731
    for w in r["plan"]["walls"]:
        ax.fill(*G(w["outer"]).T, color=".25", lw=0)
        for h in w["holes"]:
            ax.fill(*G(h).T, color="w", lw=0)
    for k, m in enumerate(r["plan"]["rooms"]):
        p = G(m["polygon"])
        ax.fill(*p.T, color="#eef3fa", lw=0)
        for q in m["partitions"]:
            ax.plot(*G(q).T, color=".25", lw=3, solid_capstyle="butt")
        c = Polygon(p).representative_point()
        ax.text(c.x, c.y, f"{r['rooms'][k]['type'][:9]}\n{m['area_m2']:.1f}", ha="center", va="center", fontsize=8)
    for i, q in enumerate(plan["rooms"]):
        p = np.array(q["polygon"])
        ax.plot(*np.vstack([p, p[:1]]).T, color="#1a9641" if i in r["idx"] else ".7", lw=1.3)
    for o in r["plan"]["openings"]:
        ax.fill(*G(o["polygon"]).T, color={"window": "#4aa3df", "door": "#f28e2b", "passage": "#ffd08a"}[o["kind"]], lw=0)
    ax.set_title(f"{r['home']} {r['bedrooms']}B{r['bathrooms']}B  IoU {r['iou_mean']:.3f}  area {r['area_err']:+.1%}  doors {r['conn_tp']}/{r['conn_true']}  wait {r['wait_s']:.0f} s", fontsize=9)
    ax.set_aspect("equal"), ax.axis("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options(ap)
    ap.add_argument("--shot", type=float, default=2.5)
    ap.add_argument("--walk", type=float, default=8.0)
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--plot")
    a = ap.parse_args()
    a.only = a.only or "H"
    rl = rooms_of(a)
    det = recognise(a, rl)
    out = process(a, rl, det)
    res = [r for r in (run(h, a, out, det) for h in sorted({h for h, _ in rl})) if r]
    for r in res:
        print(f"{r['home']} {r['bedrooms']}B{r['bathrooms']}B rooms {r['n_rooms']} photos {r['photos']} IoU mean {r['iou_mean']:.3f} min {r['iou_min']:.3f} area {r['area_true']:.0f} m2 {r['area_err']:+.1%} "
              f"bF1@10 {r['b_f1_10']:.2f} med {100 * r['b_med']:.1f} cm doors {r['conn_tp']}/{r['conn_true']} (pred {r['conn_pred']}) | shoot {r['shoot_s']:.0f} s wait {r['wait_s']:.1f} s (gpu {r['gpu_s']:.0f} cpu {r['cpu_s']:.0f} api max {r['api_s']:.0f})")
        for p in r["rooms"]:
            if p["iou"] < 0.9:
                print(f"    {p['room']} {p['type']} corners {p['corners']} IoU {p['iou']:.3f} area {p['area_err']:+.1%}")
    if res:
        f = lambda k: np.mean([r[k] for r in res])  # noqa: E731
        c = [sum(r[k] for r in res) for k in ("conn_tp", "conn_pred", "conn_true")]
        o = {k: [sum(r["openings"][k][i] for r in res) for i in range(3)] for k in ("door", "window")}
        print(f"{key_of(a) + a.name} doors P {o['door'][0] / max(o['door'][1], 1):.2f} R {o['door'][0] / max(o['door'][2], 1):.2f} windows P {o['window'][0] / max(o['window'][1], 1):.2f} R {o['window'][0] / max(o['window'][2], 1):.2f} ${f('usd'):.3f} per home")
        u = {k: [sum(r["sure"][k][i] for r in res) for i in range(2)] for k in ("door", "window")}
        print("without a question mark: " + ", ".join(f"{k}s {u[k][0]} of {u[k][1]} right; to confirm {o[k][0] - u[k][0]} of {o[k][1] - u[k][1]} right" for k in u))
        print(f"ALL {len(res)} homes IoU {f('iou_mean'):.3f} worst room {f('iou_min'):.3f} |area err| {np.mean([abs(r['area_err']) for r in res]):.1%} bF1@10 {f('b_f1_10'):.3f} conn P {c[0] / max(c[1], 1):.2f} R {c[0] / max(c[2], 1):.2f} wait {f('wait_s'):.1f} s")
    if a.out:
        Path(a.out).write_text(json.dumps(res, default=float))
    if a.plot and res:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(res)
        fig, ax = plt.subplots(-(-n // 2), min(n, 2), figsize=(10 * min(n, 2), 9 * -(-n // 2)), squeeze=False)
        for x in ax.flat[n:]:
            x.axis("off")
        for x, r in zip(ax.flat, res):
            draw(x, r)
        plt.tight_layout()
        plt.savefig(a.plot, dpi=60)


if __name__ == "__main__":
    main()
