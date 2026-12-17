"""Illustrations for docs/ARTICLE.md (run in the spatiallm env: needs shapely + plyfile).

  showcase      ETH3D "office": input photos | reconstructed metric point cloud | detected layout + desk fit check
  fit-example   one SpatialLM-Testset room: human layout vs SpatialLM layout, with the sofa fit check on both

English goes to docs/figures/<name>.svg, Chinese to docs/figures/zh/<name>.svg (same names; only the text differs).
--preview DIR also writes PNGs to DIR/en/ and DIR/zh/.

  envs/spatiallm/bin/python scripts/make_showcase_figures.py [--lang {en,zh,both}] [--preview DIR] [--scene sceneXXXX_00]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "third_party" / "SpatialLM"))

from figstyle import THEMES, plt, save  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import box as sbox  # noqa: E402

from deploy import fitcheck as fc  # noqa: E402

FIGS = ROOT / "docs" / "figures"
OUT = FIGS  # set per language in __main__: docs/figures (en) or docs/figures/zh (zh)
LANG = "en"


def tr(en, zh):
    """The text in the language being drawn."""
    return zh if LANG == "zh" else en


CN = {"bed": "床", "sofa": "沙发", "combination_sofa": "沙发", "wardrobe": "衣柜", "nightstand": "床头柜",
      "dining_table": "餐桌", "dining_table_combination": "餐桌", "coffee_table": "茶几", "tv_cabinet": "电视柜",
      "chair": "椅子", "dining_chair": "椅子", "office_chair": "椅子", "cabinet": "柜子", "cupboard": "柜子",
      "desk": "书桌", "table": "桌子", "bookcase": "书架", "bookshelf": "书架", "refrigerator": "冰箱",
      "side_table": "边几", "dresser": "斗柜", "dressing_table": "梳妆台", "shoe_cabinet": "鞋柜", "stool": "凳子",
      "plants": "绿植", "tv": "电视", "wine_cabinet": "酒柜", "entrance_cabinet": "玄关柜", "sideboard": "餐边柜"}
EN = {"bed": "Bed", "sofa": "Sofa", "combination_sofa": "Sofa", "wardrobe": "Wardrobe", "nightstand": "Nightstand",
      "dining_table": "Dining table", "dining_table_combination": "Dining table", "coffee_table": "Coffee table",
      "tv_cabinet": "TV cabinet", "chair": "Chair", "dining_chair": "Chair", "office_chair": "Chair",
      "cabinet": "Cabinet", "cupboard": "Cabinet", "desk": "Desk", "table": "Table", "bookcase": "Bookcase",
      "bookshelf": "Bookcase", "refrigerator": "Fridge", "side_table": "Side table", "dresser": "Dresser",
      "dressing_table": "Vanity", "shoe_cabinet": "Shoe cabinet", "stool": "Stool", "plants": "Plant",
      "tv": "TV", "wine_cabinet": "Wine cabinet", "entrance_cabinet": "Hall cabinet", "sideboard": "Sideboard"}


# ---------------------------------------------------------------- point cloud rendering (numpy splatting)
def read_ply(path):
    v = PlyData.read(str(path))["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    rgb = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8) if "red" in v.dtype.names else None
    return xyz, rgb


def render_points(xyz, rgb, bg, W=900, H=640, elev=38, azim=-55, cut_z=None, fov=40, splat=2):
    """Perspective 'dollhouse' view of a z-up cloud; points above cut_z (ceiling) removed; z-buffered splats."""
    if cut_z is not None:
        keep = xyz[:, 2] < cut_z
        xyz, rgb = xyz[keep], rgb[keep]
    c = np.percentile(xyz, [5, 95], axis=0).mean(0)
    rad = np.linalg.norm(np.percentile(xyz, 95, axis=0) - np.percentile(xyz, 5, axis=0)) / 2
    e, a = np.radians(elev), np.radians(azim)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # from target to eye
    dist = rad / np.tan(np.radians(fov / 2)) * 1.05
    eye = c + d * dist
    fwd = -d
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    p = xyz - eye
    z = p @ fwd
    ok = z > 0.1
    p, z, col = p[ok], z[ok], rgb[ok]
    f = (W / 2) / np.tan(np.radians(fov / 2))
    u = (W / 2 + f * (p @ right) / z).astype(int)
    v = (H / 2 - f * (p @ up) / z).astype(int)
    img = np.empty((H, W, 3), np.uint8)
    img[:] = np.array([int(bg[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)
    zbuf = np.full((H, W), np.inf)
    order = np.argsort(-z)  # far first, near overwrite
    for du in range(splat):
        for dv in range(splat):
            uu, vv = u[order] + du, v[order] + dv
            m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            uu, vv, zz, cc = uu[m], vv[m], z[order][m], col[order][m]
            closer = zz < zbuf[vv, uu]
            img[vv[closer], uu[closer]] = cc[closer]
            zbuf[vv[closer], uu[closer]] = zz[closer]
    return img


# ---------------------------------------------------------------- floor plan drawing
def draw_plan(ax, t, summary, fit=None, item_name="", label_objects=True):
    walls = summary["walls"]
    floor = fc.floor_polygon(walls)
    if floor is not None:
        for g in getattr(floor, "geoms", [floor]):
            ax.add_patch(MplPolygon(np.array(g.exterior.coords), closed=True, fc=t["plane"], ec="none", zorder=1))
    for why, geom in fc.obstacles(summary, fit["item_LxWxH_m"][2] if fit else 0.85, floor):
        if why == "door_swing":
            ax.add_patch(MplPolygon(np.array(geom.exterior.coords), closed=True, fc=t["s"][1], alpha=0.18, ec="none",
                                    zorder=2))
    for ob in summary["objects"]:
        cls = ob["class"].lower().replace(" ", "_")
        if cls in fc.NON_BLOCKING:
            continue
        cx, cy, _ = ob["center"]
        sx, sy, _ = ob["size_m"]
        fp = affinity.rotate(sbox(cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2), ob.get("yaw_rad", 0.0),
                             origin=(cx, cy), use_radians=True)
        ax.add_patch(MplPolygon(np.array(fp.exterior.coords), closed=True, fc=t["muted"], alpha=0.35,
                                ec=t["muted"], lw=0.8, zorder=3))
        names = CN if LANG == "zh" else EN
        if label_objects and sx * sy > 0.35 and cls in names:
            ax.text(cx, cy, names[cls], ha="center", va="center", fontsize=7.5, color=t["ink"], zorder=6)
    for w in walls:
        ax.plot([w["a"][0], w["b"][0]], [w["a"][1], w["b"][1]], color=t["ink"], lw=2.4, solid_capstyle="round",
                zorder=4)
    wmap = {w["id"]: w for w in walls}
    for o in summary["openings"]:
        w = wmap.get(o["wall_id"])
        if w is None:
            continue
        a, u, _, _ = fc._frame(w)
        s = float(np.dot(np.array(o["center"][:2]) - a, u))
        p0, p1 = a + u * (s - o["width_m"] / 2), a + u * (s + o["width_m"] / 2)
        if o["type"] == "door":
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=t["plane"], lw=3.2, zorder=5)  # gap in the wall
        else:
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=t["s"][0], lw=2.4, zorder=5)
    if fit:
        L, W, _ = fit["item_LxWxH_m"]
        for r in fit["walls"]:
            if not r["fits"]:
                continue
            w = wmap[r["wall_id"]]
            a, u, _, _ = fc._frame(w)
            n = fc._interior_normal(w, floor)
            s = r["place_at_m"]
            pts = [a + u * (s - L / 2) + n * 0.03, a + u * (s + L / 2) + n * 0.03,
                   a + u * (s + L / 2) + n * (W + 0.03), a + u * (s - L / 2) + n * (W + 0.03)]
            ax.add_patch(MplPolygon(np.array(pts), closed=True, fc=t["s"][2], alpha=0.35, ec=t["s"][2], lw=1.4,
                                    zorder=6))
    ax.set_aspect("equal")
    ax.axis("off")
    return floor


def scale_bar(ax, t, floor):
    x0, y0, x1, y1 = floor.bounds
    ax.plot([x0, x0 + 1], [y0 - 0.35, y0 - 0.35], color=t["ink2"], lw=1.5)
    ax.text(x0 + 0.5, y0 - 0.45, tr("1 m", "1 米"), ha="center", va="top", fontsize=8, color=t["ink2"])


def plan_legend(fig, t, y_px, item):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    h = fig.get_figheight() * 100
    handles = [Line2D([], [], color=t["ink"], lw=2.4), Line2D([], [], color=t["s"][0], lw=2.4),
               Patch(fc=t["s"][1], alpha=0.25, ec="none"), Patch(fc=t["muted"], alpha=0.45, ec=t["muted"]),
               Patch(fc=t["s"][2], alpha=0.4, ec=t["s"][2])]
    labels = [tr("Wall", "墙"), tr("Window", "窗"), tr("Clearance kept in front of doors", "门口要留的通行区"),
              tr("Existing furniture (footprint)", "已有家具（占地）"), tr(f"Fits: {item}", f"放得下：{item}")]
    fig.legend(handles, labels, loc="upper left",
               bbox_to_anchor=(0.012, 1 - y_px / h), ncol=5, frameon=False, fontsize=9.5, labelcolor=t["ink2"],
               handlelength=1.6, columnspacing=1.6)


def heading(fig, t, title, sub):
    h = fig.get_figheight() * 100
    fig.text(0.02, 1 - 16 / h, title, fontsize=15, fontweight="bold", color=t["ink"], va="top")
    fig.text(0.02, 1 - 46 / h, sub, fontsize=10, color=t["ink2"], va="top")


def summary_from_layout_txt(path):
    from spatiallm import Layout

    from scripts.eval_fit import summarize

    return summarize(Layout(Path(path).read_text()))


# ---------------------------------------------------------------- figures
def fig_showcase(theme, prev, base, decode="greedy"):
    t = THEMES[theme]
    rec, lay = base / "recon", base / f"layout_{decode}"
    if not (lay / "summary.json").exists():
        print("showcase: no layout yet")
        return
    meta = json.loads((rec / "meta.json").read_text())
    cams = json.loads((rec / "cameras.json").read_text())
    summ = json.loads((lay / "summary.json").read_text())
    xyz, rgb = read_ply(lay / "points_aligned.ply")
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor(t["bg"])
    plan_legend(fig, t, 74, tr("desk", "书桌"))
    heading(fig, t, tr("End-to-end example: ETH3D office, 12 photos → metric point cloud → detected layout → "
                       "where the desk goes",
                       "端到端示例：ETH3D 办公室，12 张照片 → 米制点云 → 自动识别的布局 → 书桌放哪"),
            tr(f"MapAnything-Apache reconstruction {meta['inference_s']:.0f} s, SpatialLM layout "
               f"{summ['timing']['layout_s']:.0f} s (Mac GPU); photos and ground truth from ETH3D (CC BY-NC-SA 4.0)",
               f"MapAnything-Apache 重建 {meta['inference_s']:.0f} s，SpatialLM 识别 {summ['timing']['layout_s']:.0f} s"
               "（Mac GPU）；照片与真值来自 ETH3D（CC BY-NC-SA 4.0）"))
    # 1) photo contact sheet: 6 of the inputs
    names = sorted(cams)[:: max(1, len(cams) // 6)][:6]
    img_dir = ROOT / "data" / "mapa_bench" / "eth3d" / "office" / "images"
    gs = fig.add_gridspec(3, 2, left=0.02, right=0.3, top=0.76, bottom=0.04, wspace=0.04, hspace=0.05)
    for k, nm in enumerate(names):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        im = Image.open(img_dir / nm).convert("RGB")
        im.thumbnail((360, 360))
        ax.imshow(np.asarray(im))
        ax.axis("off")
    fig.text(0.02, 0.79, tr("① Input photos (6 of the 12)", "① 输入照片（12 张中的 6 张）"), fontsize=10.5, fontweight="bold", color=t["ink"])
    # 2) point cloud render, ceiling removed
    ax = fig.add_axes([0.32, 0.03, 0.36, 0.73])
    ceil = summ.get("ceiling_height_m") or np.percentile(xyz[:, 2], 99)
    ax.imshow(render_points(xyz, rgb, t["bg"], cut_z=ceil - 0.35))
    ax.axis("off")
    fig.text(0.33, 0.79, tr("② Reconstructed metric point cloud (ceiling removed)", "② 重建出的米制点云（去掉天花板）"),
             fontsize=10.5, fontweight="bold", color=t["ink"])
    # 3) floor plan
    ax = fig.add_axes([0.71, 0.06, 0.27, 0.66])
    fv = fc.fit_verdict(summ, xyz, 1.2, 0.6, 0.75)  # same rule as deploy/layout.py --fit 1.2x0.6x0.75
    floor = draw_plan(ax, t, summ, fv["by_furniture_boxes"], tr("desk", "书桌"))
    if floor is not None:
        scale_bar(ax, t, floor)
        ext = summ["room_extent_m"]
        n_ok = sum(w["fits"] for w in fv["by_furniture_boxes"]["walls"])
        agree = fv["verdict"] != "please_check"
        if LANG == "zh":
            word = {"fits": "放得下", "does_not_fit": "放不下", "please_check": "请确认"}[fv["verdict"]]
            head = f"③ 布局 + 书桌 1.2×0.6 m 放哪（房间约 {ext[0]:.1f}×{ext[1]:.1f} m）"
            verdict = f"结论：{word}（{n_ok} 面墙可放；家具框、点云两个意见{'一致' if agree else '不一致'}）"
        else:
            walls = f"{n_ok} wall{'' if n_ok == 1 else 's'}"
            head = f"③ Layout + 1.2×0.6 m desk (room ≈ {ext[0]:.1f}×{ext[1]:.1f} m)"
            verdict = {"fits": f"Verdict: fits on {walls} (boxes and point cloud agree)",
                       "does_not_fit": "Verdict: does not fit (boxes and point cloud agree)",
                       "please_check": f"Verdict: please check (boxes: {walls}; point cloud disagrees)"}[fv["verdict"]]
        fig.text(0.71, 0.79, head, fontsize=10.5, fontweight="bold", color=t["ink"])
        fig.text(0.71, 0.755, verdict, fontsize=9.5, color=t["ink2"])
    save(fig, OUT / "showcase-office", theme, prev)


def fig_fit_example(theme, prev, scene, pred_dir):
    t = THEMES[theme]
    T = ROOT / "data" / "spatiallm_testset" / "layout"
    gt = summary_from_layout_txt(T / f"{scene}.txt")
    pr = summary_from_layout_txt(Path(pred_dir) / f"{scene}.txt")
    L, W, H = 2.0, 0.9, 0.85
    fig = plt.figure(figsize=(11.8, 6.2), dpi=100)
    fig.patch.set_facecolor(t["bg"])
    heading(fig, t, tr("How the fit check decides: the same room, human-annotated vs SpatialLM's automatic layout",
                       "摆放检查怎么判断：同一个房间，人工标注 vs SpatialLM 自动识别"),
            tr(f"3-seat sofa 2.0×0.9×0.85 m: fits if some wall has a long enough free run within the sofa's depth and is "
               f"tall enough (SpatialLM-Testset {scene}, CC BY-NC 4.0)",
               f"三人沙发 2.0×0.9×0.85 m；逐面墙找“家具深度以内”最长的空余段，够长且墙够高才算放得下（SpatialLM-Testset {scene}，CC BY-NC 4.0）"))
    plan_legend(fig, t, 72, tr("3-seat sofa", "三人沙发"))
    pts = np.array([p for s_ in (gt, pr) for w in s_["walls"] for p in (w["a"], w["b"])])
    lo, hi = pts.min(0) - 0.3, pts.max(0) + 0.3
    lo[1] -= 0.5  # room for the scale bar
    for k, (s, title) in enumerate([(gt, tr("Human-annotated layout (ground truth)", "人工标注的布局（真值）")),
                                    (pr, tr("SpatialLM layout", "SpatialLM 从点云识别的布局"))]):
        ax = fig.add_axes([0.03 + k * 0.49, 0.04, 0.45, 0.74])
        r = fc.fit_check(s, L, W, H)
        floor = draw_plan(ax, t, s, r)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])  # same scale in both panels
        if floor is not None:
            scale_bar(ax, t, floor)
        verdict = tr("fits", "放得下") if r["any_wall_fits"] else tr("does not fit", "放不下")
        ax.set_title(tr(f"{title} → {verdict}, longest free run {r['max_free_run_m']:.2f} m",
                        f"{title} → {verdict}，最长空余 {r['max_free_run_m']:.2f} m"), loc="left", fontsize=10.5,
                     color=t["ink"], fontweight="bold", pad=8)
    save(fig, OUT / "fit-example", theme, prev)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "zh", "both"], default="both",
                    help="en -> docs/figures/, zh -> docs/figures/zh/ (default: both)")
    ap.add_argument("--preview", help="also write PNG previews to PREVIEW/en/ and PREVIEW/zh/")
    ap.add_argument("--showcase", default=str(ROOT / "results" / "showcase_eth3d_office"))
    ap.add_argument("--scene", default="scene0000_00")
    ap.add_argument("--pred", default=str(ROOT / "results" / "spatiallm" / "pred_greedy"))
    a = ap.parse_args()
    for LANG in (["en", "zh"] if a.lang == "both" else [a.lang]):
        OUT = FIGS if LANG == "en" else FIGS / "zh"
        OUT.mkdir(parents=True, exist_ok=True)
        prev = None
        if a.preview:
            prev = Path(a.preview) / LANG
            prev.mkdir(parents=True, exist_ok=True)
        for th in ("light", "dark"):
            fig_showcase(th, prev, Path(a.showcase))
            if (Path(a.pred) / f"{a.scene}.txt").exists():
                fig_fit_example(th, prev, a.scene, a.pred)
        print(f"showcase figures ({LANG}) ->", OUT)
