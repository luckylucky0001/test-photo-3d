"""Figures of docs/FLOORPLAN.md (English: docs/figures, Chinese: docs/figures/zh; light and dark).

    envs/plan/bin/python scripts/make_floorplan_figures.py [--preview dir]
Reads results/floorplan/*.json only.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polylabel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_figures as mf  # noqa: E402
from figstyle import THEMES, arrow, box, canvas, plt, save, text  # noqa: E402
from make_figures import dot, fig_axes, heading, legend_keys, panel_title, tr  # noqa: E402

RES = ROOT / "results/floorplan"
OPEN = {"window": 0, "door": 1, "passage": 1}
ROOMS_ZH = {"BEDROOM": "卧室", "ROOM": "房间", "BATHROOM": "卫浴", "KITCHEN": "厨房", "CORRIDOR": "过道", "LIVING_ROOM": "客厅", "LIVING_DINING": "客餐厅", "DINING": "餐厅",
            "KITCHEN_DINING": "餐厨", "STOREROOM": "储藏间"}
ROOMS_EN = {"BEDROOM": "Bedroom", "ROOM": "Room", "BATHROOM": "Bath", "KITCHEN": "Kitchen", "CORRIDOR": "Hall", "LIVING_ROOM": "Living", "LIVING_DINING": "Living/dining", "DINING": "Dining",
            "KITCHEN_DINING": "Kitchen/dining", "STOREROOM": "Storage"}


def load(name):
    f = RES / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def out(name):
    return mf.OUT / name


def room_label(kind):
    d = ROOMS_ZH if mf.LANG == "zh" else ROOMS_EN
    parts = [d.get(k, k.title()) for k in kind.split("+") if k != "CORRIDOR" or "+" not in kind]
    return " + ".join(parts[:2])


def draw_home(ax, t, h, truth=True, labels=True):
    """One home in a drawing area: walls, openings, partitions, room names; true outline on top."""
    R, o = np.array(h["R"]), np.array(h["t"])
    G = lambda p: np.asarray(p, float) @ R.T + o  # noqa: E731
    pts = np.concatenate([G(w["outer"]) for w in h["plan"]["walls"]])
    # turn the home upright: longest wall direction horizontal
    e = np.concatenate([np.diff(np.vstack([r["polygon"], r["polygon"][:1]]), axis=0) @ R.T for r in h["plan"]["rooms"]])
    a = np.arctan2(e[:, 1], e[:, 0])
    w = np.linalg.norm(e, axis=1)
    th = np.angle((w * np.exp(4j * a)).sum()) / 4
    c, s = np.cos(-th), np.sin(-th)
    U = np.array([[c, -s], [s, c]])
    T = lambda p: G(p) @ U.T  # noqa: E731
    W = lambda p: np.asarray(p, float) @ U.T  # noqa: E731
    for q in h["plan"]["walls"]:
        ax.fill(*T(q["outer"]).T, color=t["ink"], alpha=0.82, lw=0, zorder=1)
        for k in q["holes"]:
            ax.fill(*T(k).T, color=t["bg"], lw=0, zorder=1.1)
    for k, m in enumerate(h["plan"]["rooms"]):
        p = T(m["polygon"])
        ax.fill(*p.T, color=t["plane"], lw=0, zorder=2)
        for q in m.get("partitions", []):
            ax.plot(*T(q).T, color=t["ink"], alpha=0.82, lw=2.4, solid_capstyle="butt", zorder=2.5)
        if labels and Polygon(p).area > 3.4:
            kind = h["rooms"][k]["type"]
            free = Polygon(p)
            for i in m.get("partitions", []):
                free = free.difference(LineString(T(i)).buffer(0.1))
            free = affinity.scale(max(getattr(free, "geoms", [free]), key=lambda g: g.area), 0.7, 1, origin=(0, 0))  # text is wider than high
            x = polylabel(free, 0.05)
            r = free.boundary.distance(x)
            lo, hi = np.array(free.bounds[:2]), np.array(free.bounds[2:])
            grid = [Point(u, v) for u in np.linspace(lo[0], hi[0], 40) for v in np.linspace(lo[1], hi[1], 40)]
            good = [g for g in grid if free.contains(g) and free.boundary.distance(g) > min(0.85 * r, 0.8)] or [x]
            x = min(good, key=free.centroid.distance)  # near the middle, among the places with enough room
            y0, y1 = free.bounds[1], free.bounds[3]
            wide = min((c.length for y in (x.y - 0.35, x.y, x.y + 0.35) if y0 < y < y1 for c in [free.intersection(LineString([(lo[0] - 1, y), (hi[0] + 1, y)]))]
                        for c in getattr(c, "geoms", [c]) if c.distance(x) < 0.4), default=0) / 0.7
            fits = lambda q: sum(0.6 if ord(k) > 0x2E80 else 0.37 for k in q) < wide  # noqa: E731  # meters that the text covers at this scale
            full = "" if kind == "BATHROOM" and m["area_m2"] > 12 or r < 0.55 else room_label(kind)  # the dataset calls one hall with a bath "bathroom"
            name = next((q + "\n" for q in (full, full.split(" + ")[-1], full.split(" + ")[-1].split("/")[0]) if q and fits(q)), "")
            area = f"{m['area_m2']:.1f}" + (" m²" if fits(f"{m['area_m2']:.1f} m²") else "")
            ax.text(x.x / 0.7, x.y, name + area, ha="center", va="center", fontsize=6.4, color=t["ink2"], zorder=5, linespacing=1.25)
    for q in h["plan"]["openings"]:
        ax.fill(*T(q["polygon"]).T, color=t["s"][OPEN[q["kind"]]], lw=0, zorder=3)
    if truth:
        for p in h["true"]:
            p = W(p)
            ax.plot(*np.vstack([p, p[:1]]).T, color=t["s"][2], lw=1.0, zorder=4)
    q = T(np.concatenate([w["outer"] for w in h["plan"]["walls"]]))
    ax.set_aspect("equal"), ax.axis("off")
    return q.min(0), q.max(0), pts


def fig_homes(theme, prev):
    H = (load("check_homes_offline") or []) + (load("fresh_homes_offline") or [])  # third and fourth held-out set
    if not H:
        return
    t = THEMES[theme]
    n, nc = len(H), 3
    nr = -(-n // nc)
    w, h, top = 1180, 200 + 330 * nr, 155
    fig, axs = plt.subplots(nr, nc, figsize=(w / 100, h / 100), dpi=100, squeeze=False)
    fig.patch.set_facecolor(t["bg"])
    fig.subplots_adjust(left=0.015, right=0.985, top=1 - top / h, bottom=0.015, wspace=0.04, hspace=0.17)
    iou, area = np.mean([x["iou_mean"] for x in H]), np.mean([abs(x["area_err"]) for x in H])
    heading(fig, t, tr(f"{n} homes the method never saw: mean room overlap {iou:.0%}, floor area off by {area:.1%} on average",
                       f"{n} 套从没见过的房子：房间平均重合度 {iou:.0%}，总面积平均误差 {area:.1%}"),
            tr("Photos → plan, fully offline. All homes of the last two held-out sets are shown. Real apartment layouts (Swiss Dwellings, CC BY 4.0), rendered photos, simulated AR drift.\nThe current door and window rules had already seen the first eight homes; for doors and windows, only the last five are an unseen test.",
               "照片 → 平面图，完全离线。最后两批留出的房子全部列出，没有挑选。户型是真实公寓（Swiss Dwellings，CC BY 4.0），照片为渲染，AR 漂移为模拟。\n现在的门窗规则参考过前 8 套；对门窗来说，只有最后 5 套是没见过的测试。"))
    legend_keys(fig, t, [(tr("Window", "窗"), t["s"][0], {"marker": "s"}), (tr("Door or passage", "门或门洞"), t["s"][1], {"marker": "s"}), (tr("True room outline", "真实房间轮廓"), t["s"][2], {"marker": "_"})], y_px=94)
    for ax in axs.flat:
        ax.axis("off")
    big = 0
    for ax, x in zip(axs.flat, H):
        lo, hi, _ = draw_home(ax, t, x)
        big = max(big, (hi - lo)[0] / 1.18, (hi - lo)[1])
        ax._c = (lo + hi) / 2
        ax.set_title(f"{x['bedrooms']}B{x['bathrooms']}B · {x['area_true']:.0f} m²   " + tr(f"overlap {x['iou_mean']:.0%} · doors between rooms {x['conn_tp']}/{x['conn_true']}", f"重合 {x['iou_mean']:.0%} · 房间之间的门 {x['conn_tp']}/{x['conn_true']}"),
                     loc="left", fontsize=9.5, color=t["ink"], fontweight="bold", pad=5)
    for ax in axs.flat[:n]:
        ax.set_xlim(ax._c[0] - big * 0.59, ax._c[0] + big * 0.59), ax.set_ylim(ax._c[1] - big / 2, ax._c[1] + big / 2)
    save(fig, out("floorplan-homes"), theme, prev)


def fig_tiers(theme, prev):
    D = load("dev_recognition")
    if not D:
        return
    t = THEMES[theme]
    rows = D["rows"]
    fig, axs = fig_axes(t, 1180, 215 + 38 * len(rows), ncols=4, left_px=270, right_px=40, top_px=165, bottom_px=42, wspace=0.2)
    heading(fig, t, tr("Recognizing doors and windows: Haiku comes close to Sonnet and Opus at 1/20 to 1/35 of the price", "识别门窗：Haiku 只比 Sonnet、Opus 低几个点，价格是它们的 1/20 到 1/35"),
            tr(f"{D['n_rooms']} development rooms, one photo per request, low effort. The recognizer changes the outline by less than 3 points; doors and windows by much more.\nCost is for a home of 8 rooms. “Offline” models run on the same machine and cost nothing per call.",
               f"{D['n_rooms']} 个开发房间，每次请求一张照片，low effort。换识别模型，轮廓重合度相差不到 3 个点，门窗差得多。\n费用按 8 间房的房子计算。“离线”模型在本机运行，没有调用费。"))
    spec = [("own_iou", tr("Room outline overlap (IoU)", "房间轮廓重合度（IoU）"), (0.85, 0.95), "{:.3f}"), ("door_f1", tr("Doors (F1)", "门（F1）"), (0.3, 1.0), "{:.2f}"),
            ("window_f1", tr("Windows (F1)", "窗（F1）"), (0.3, 1.0), "{:.2f}"), ("usd_home", tr("US$ per home (log)", "每套房费用（美元，对数）"), (0.004, 2.0), "${:.2f}")]
    for ax, (k, title, lim, f) in zip(axs, spec):
        ax.set_xlim(*lim), ax.set_ylim(len(rows) - 0.4, -0.6)
        if k == "usd_home":
            ax.set_xscale("log"), ax.set_xticks([0.01, 0.1, 1]), ax.set_xticklabels(["$0.01", "$0.10", "$1"]), ax.minorticks_off()
        if k == "own_iou":
            ax.set_xticks([0.85, 0.90, 0.95])
        panel_title(ax, t, title)
        for i, r in enumerate(rows):
            v = r.get(k)
            if k == "usd_home" and not v:
                ax.text(lim[0] * 1.05, i, tr("free", "免费"), va="center", fontsize=9.5, color=t["ink2"])
                continue
            if v is None:
                ax.text(lim[0], i, "–", va="center", fontsize=9.5, color=t["ink2"])
                continue
            c = t["s"][0] if r["kind"] == "api" else t["s"][2] if r["kind"] == "local" else t["muted"]
            dot(ax, t, v, i, c)
            left = v > (np.sqrt(lim[0] * lim[1]) if k == "usd_home" else np.mean(lim))
            ax.annotate(f.format(v), (v, i), xytext=(-9 if left else 9, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=9.5, color=t["ink"])
    axs[0].set_yticks(range(len(rows)))
    axs[0].set_yticklabels([r["name_zh"] if mf.LANG == "zh" else r["name"] for r in rows], fontsize=10, color=t["ink"])
    legend_keys(fig, t, [(tr("Claude API", "Claude API"), t["s"][0], {}), (tr("Offline model (Apache-2.0)", "离线模型（Apache-2.0）"), t["s"][2], {}), (tr("No recognition, geometry only", "不做识别，只用几何"), t["muted"], {})], y_px=94)
    save(fig, out("floorplan-recognition"), theme, prev)


def fig_wait(theme, prev):
    D = load("wait")
    if not D:
        return
    t = THEMES[theme]
    H = D["homes"]
    fig, axs = fig_axes(t, 1180, 190 + 34 * len(H), ncols=1, left_px=215, right_px=70, top_px=128, bottom_px=48)
    ax = axs[0]
    hi = max(h["live_s"] for h in H)
    heading(fig, t, tr(f"Waiting after the last photo: about {hi:.0f} s in {len(H)} test homes when photos are processed while shooting", f"拍完最后一张后的等待：边拍边算，{len(H)} 套测试房子约 {hi:.0f} 秒"),
            tr(f"Measured on {D['machine']}, offline, with the real program. While shooting: one photo every 2.5 s, 8 s to walk to the next room.\nReconstruction, recognition, outlines and assembly included; uploading and loading the models (about 15 s, once) are not.",
               f"在 {D['machine_zh']} 上用真实程序实测，全程离线。边拍边算：每 2.5 秒一张，换房间 8 秒。\n包含重建、识别、轮廓和拼合，不含上传和加载模型（约 15 秒，只需一次）。"))
    ax.set_xlim(0, max(h["after_s"] for h in H) * 1.1), ax.set_ylim(len(H) - 0.4, -0.6)
    for i, h in enumerate(H):
        ax.plot([h["live_s"], h["after_s"]], [i, i], color=t["axis"], lw=1.5, zorder=2)
        dot(ax, t, h["after_s"], i, t["s"][1]), dot(ax, t, h["live_s"], i, t["s"][0])
        ax.annotate(f"{h['live_s']:.1f} s", (h["live_s"], i), xytext=(0, 9), textcoords="offset points", ha="center", va="bottom", fontsize=9.5, color=t["ink"])
        ax.annotate(f"{h['after_s']:.0f} s", (h["after_s"], i), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9.5, color=t["ink"])
    ax.set_yticks(range(len(H)))
    ax.set_yticklabels([tr(f"{h['bedrooms']}B{h['bathrooms']}B · {h['n_rooms']} rooms · {h['photos']} photos", f"{h['bedrooms']}B{h['bathrooms']}B · {h['n_rooms']} 间 · {h['photos']} 张") for h in H], fontsize=10, color=t["ink"])
    ax.set_xlabel(tr("seconds", "秒"), fontsize=10, color=t["ink2"])
    legend_keys(fig, t, [(tr("Processed while shooting", "边拍边算"), t["s"][0], {}), (tr("Everything processed after shooting", "全部拍完再算"), t["s"][1], {})], y_px=94)
    save(fig, out("floorplan-wait"), theme, prev)


STEPS = [("real_photos_1_as_is", "Photo as it is, model's own geometry", "照片原样输入，直接用模型的几何"), ("real_photos_2_pad", "+ gray border: photo at the model's native field of view", "+ 灰边：让照片符合模型熟悉的视场角"),
         ("real_photos_3_pad_align", "+ true camera rays, photos aligned with each other", "+ 用真实相机光线，照片之间互相对齐"), ("real_photos_4_pad_align_floor", "+ floor plane from the AR session", "+ AR 会话给出的地面高度"),
         ("real_photos_5_all", "+ doors, windows, tall furniture recognized offline", "+ 离线识别门、窗和高家具")]


def fig_steps(theme, prev):
    D = [(load(k), en, zh) for k, en, zh in STEPS]
    if any(d is None for d, *_ in D):
        return
    t = THEMES[theme]
    fig, axs = fig_axes(t, 1180, 170 + 42 * len(D), ncols=3, left_px=430, right_px=50, top_px=120, bottom_px=42, wspace=0.14)
    m = lambda d, k, g=np.mean: float(g([abs(x[k]) for x in d]))  # noqa: E731
    a, b = m(D[0][0], "b_f1_10"), m(D[-1][0], "b_f1_10")
    heading(fig, t, tr(f"Real photos, laser-scanned rooms: walls placed within 10 cm go from {a:.0%} to {b:.0%}", f"真实照片、激光扫描真值：误差 10 cm 以内的墙从 {a:.0%} 提高到 {b:.0%}"),
            tr("10 real rooms, 20 photos each, cropped to a phone's 67° field of view. AR poses are the dataset's camera poses (no drift).\nThe reconstruction model was trained on other rooms of the same dataset, so expect somewhat worse in unfamiliar homes.",
               "10 个真实房间，每间 20 张照片，裁到手机主摄的 67° 视场角。AR 位姿用数据集自带的相机位姿（没有漂移）。\n重建模型训练时用过同一数据集的其他房间，陌生住宅里预计会差一些。"))
    spec = [("b_f1_10", tr("Walls within 10 cm (F1)", "10 cm 以内的墙（F1）"), (0.5, 1.0), lambda v: f"{v:.0%}"), ("b_med", tr("Median wall offset (cm)", "墙的位置误差中位（cm）"), (0, 10), lambda v: f"{v:.1f}"),
            ("area_err", tr("Floor area error", "面积误差"), (0, 0.1), lambda v: f"{v:.1%}")]
    for ax, (k, title, lim, f) in zip(axs, spec):
        ax.set_xlim(*lim), ax.set_ylim(len(D) - 0.4, -0.6)
        panel_title(ax, t, title)
        if k != "b_med":
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        for i, (d, *_) in enumerate(D):
            v = 100 * m(d, k, np.median) if k == "b_med" else m(d, k)
            dot(ax, t, v, i, t["s"][0] if i == len(D) - 1 else t["muted"])
            left = v > np.mean(lim)
            ax.annotate(f(v), (v, i), xytext=(-9 if left else 9, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=9.5, color=t["ink"], fontweight="bold" if i == len(D) - 1 else "normal")
    axs[0].set_yticks(range(len(D)))
    axs[0].set_yticklabels([zh if mf.LANG == "zh" else en for _, en, zh in D], fontsize=10, color=t["ink"])
    save(fig, out("floorplan-real-photos"), theme, prev)


def fig_apartments(theme, prev):
    D = load("hl2_apartments")
    if not D:
        return
    t = THEMES[theme]
    w, h = 1180, 700
    fig, axs = plt.subplots(1, 2, figsize=(w / 100, h / 100), dpi=100)
    fig.patch.set_facecolor(t["bg"])
    fig.subplots_adjust(left=0.02, right=0.98, top=1 - 135 / h, bottom=0.02, wspace=0.05)
    med = 100 * np.median([r["b_med"] for r in D["rooms"]])
    heading(fig, t, tr(f"Two real, lived-in apartments: from point cloud to plan the walls are off by {med:.1f} cm (median)", f"两套真实、有人住的公寓：从点云到平面图，墙的位置误差中位 {med:.1f} cm"),
            tr("Only the outline and assembly steps are tested here: the input is a HoloLens 2 scan, not photos. Data: HoloLens 2 apartment dataset, CC BY 4.0, doi 10.5281/zenodo.24345251.",
               "这里只测“点云 → 轮廓 → 拼合”：输入是 HoloLens 2 扫描，不是照片。数据：HoloLens 2 apartment dataset，CC BY 4.0，doi 10.5281/zenodo.24345251。"))
    legend_keys(fig, t, [(tr("Our plan", "我们的平面图"), t["s"][0], {"marker": "s"}), (tr("Building model (truth)", "建筑模型（真值）"), t["s"][2], {"marker": "_"})])
    for ax, H in zip(axs, D["homes"]):
        for r in H["rooms"]:
            p, q = np.array(r["pred"]), np.array(r["true"])
            ax.fill(*p.T, color=t["tint"][0], lw=0, zorder=1)
            ax.plot(*np.vstack([p, p[:1]]).T, color=t["s"][0], lw=2.2, zorder=2)
            ax.plot(*np.vstack([q, q[:1]]).T, color=t["s"][2], lw=1.2, zorder=3)
            c = Polygon(q).representative_point()
            iou = Polygon(p).buffer(0).intersection(Polygon(q)).area / Polygon(p).buffer(0).union(Polygon(q)).area
            ax.text(c.x, c.y, f"{iou:.0%}", ha="center", va="center", fontsize=9, color=t["ink"])
        ax.set_title(tr(f"Apartment {H['home']} · {len(H['rooms'])} rooms · room overlap (IoU) in each room", f"公寓 {H['home']} · {len(H['rooms'])} 个房间 · 图中数字为每间的重合度（IoU）"), loc="left", fontsize=10.5, color=t["ink"], fontweight="bold")
        ax.set_aspect("equal"), ax.axis("off")
    save(fig, out("floorplan-apartments"), theme, prev)


def fig_pipeline(theme, prev):
    t = THEMES[theme]
    fig, ax = canvas(t, 1180, 470)
    text(ax, t, 24, 18, tr("From phone photos to a floor plan of the whole home", "从手机照片到整套房子的平面图"), 20, weight="bold")
    text(ax, t, 24, 48, tr("All models and libraries used may be used commercially. Steps 2 and 3 run while the user is still shooting.", "用到的模型和库都可以商用。第 2、3 步在用户拍摄时就开始运行。"), 13, color=t["ink2"])
    cols = [(24, "1", tr("Phone app", "手机 App"), tr("8–20 photos per room,\n“next room” button,\none AR session for\nthe whole home", "每间 8–20 张照片，\n点“下一间”，\n整套房子用同一个\nAR 会话"), 0),
            (256, "2", tr("3D from photos", "照片 → 3D"), tr("MapAnything-Apache\nwith a gray border,\n4 photos at a time\n(GPU)", "MapAnything-Apache\n加灰边输入，\n每 4 张一组\n（GPU）"), 0),
            (488, "4", tr("Align and measure", "对齐并量准"), tr("True camera rays, AR\nposes and floor height;\nphotos corrected\nagainst each other (CPU)", "真实相机光线、AR 位姿\n和地面高度；\n照片之间互相校正\n（CPU）"), 2),
            (720, "5", tr("Room outline", "房间轮廓"), tr("Wall lines, minimum\ncut for any shape,\npartition walls, doors\nand windows (CPU)", "提取墙线，用最小割\n适应任意形状，\n加上隔墙和门窗\n（CPU）"), 2),
            (952, "6", tr("Whole home", "整套拼合"), tr("Rooms joined at their\ncommon doors, wall\nthickness, door graph\n(CPU, 0.05 s)", "用共用的门把房间\n拼起来，得到墙厚\n和连通关系\n（CPU，0.05 秒）"), 2)]
    for x, n, ti, body, c in cols:
        box(ax, t, x, 100, 204, 176, fill=t["tint"][c], edge=t["border"])
        ax.add_patch(plt.Circle((x + 24, 126), 12, color=t["s"][c], zorder=4))
        text(ax, t, x + 24, 126.5, n, 12, color=t["on_fill"], weight="bold", ha="center", va="center", z=6)
        text(ax, t, x + 44, 118, ti, 14, weight="bold")
        text(ax, t, x + 16, 152, body, 12.5, color=t["ink2"], ls=1.5)
    for x in (228, 460, 692, 924):
        arrow(ax, t, (x + 2, 188), (x + 26, 188))
    box(ax, t, 256, 330, 436, 112, fill=t["tint"][1], edge=t["border"])
    ax.add_patch(plt.Circle((280, 356), 12, color=t["s"][1], zorder=4))
    text(ax, t, 280, 356.5, "3", 12, color=t["on_fill"], weight="bold", ha="center", va="center", z=6)
    text(ax, t, 300, 348, tr("What is in the photo?", "照片里有什么？"), 14, weight="bold")
    text(ax, t, 272, 380, tr("Doors, windows, tall furniture as boxes. Claude Haiku 5.5 (about\nUS$0.02 per home) or Grounding DINO on your own GPU (offline).", "用框标出门、窗、高家具。Claude Haiku 5.5（每套约 0.02 美元），\n或在自己的 GPU 上离线跑 Grounding DINO。"), 12.5, color=t["ink2"], ls=1.5)
    arrow(ax, t, (126, 278), (254, 372), rad=0.25), arrow(ax, t, (590, 328), (590, 280)), arrow(ax, t, (694, 386), (806, 280), rad=0.25)
    box(ax, t, 870, 330, 286, 112, fill=t["bg"], edge=t["border"], dashed=True)
    text(ax, t, 888, 348, tr("Result", "结果"), 14, weight="bold")
    text(ax, t, 888, 380, tr("Vector plan (JSON): rooms, walls,\ndoors, windows, sizes in meters", "矢量平面图（JSON）：房间、墙、\n门、窗，尺寸单位为米"), 12.5, color=t["ink2"], ls=1.5)
    arrow(ax, t, (1054, 278), (1054, 328))
    save(fig, out("floorplan-pipeline"), theme, prev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path)
    ap.add_argument("--only")
    a = ap.parse_args()
    for lang, d in (("en", ROOT / "docs/figures"), ("zh", ROOT / "docs/figures/zh")):
        mf.LANG, mf.OUT = lang, d
        d.mkdir(parents=True, exist_ok=True)
        prev = a.preview / lang if a.preview else None
        if prev:
            prev.mkdir(parents=True, exist_ok=True)
        for f in (fig_pipeline, fig_homes, fig_tiers, fig_wait, fig_steps, fig_apartments):
            if not a.only or a.only in f.__name__:
                for theme in ("light", "dark"):
                    f(theme, prev)


if __name__ == "__main__":
    main()
