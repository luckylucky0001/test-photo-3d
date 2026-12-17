"""Data figures for docs/ARTICLE.md (light + dark SVG), drawn from results/.  Missing inputs are skipped.

English goes to docs/figures/<name>.svg, Chinese to docs/figures/zh/<name>.svg (same names, same data and layout;
only the text differs).  --preview DIR also writes PNGs to DIR/en/ and DIR/zh/.

  envs/mapa/bin/python scripts/make_figures.py [--lang {en,zh,both}] [--preview DIR]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import THEMES, plt, save  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIGS = ROOT / "docs" / "figures"
OUT = FIGS  # set per language in __main__: docs/figures (en) or docs/figures/zh (zh)
LANG = "en"


def tr(en, zh):
    """The text in the language being drawn."""
    return zh if LANG == "zh" else en


NAMES = {"mapanything": "MapAnything", "mapanything_apache": "MapAnything-Apache", "da3_nested": "DA3-Nested",
         "da3_giant": "DA3-Giant", "da3_large": "DA3-Large", "vggt": "VGGT", "pi3": "Pi3",
         "worldmirror": "WorldMirror", "anysplat": "AnySplat"}
METRIC = {"mapanything", "mapanything_apache", "da3_nested"}
DS_NAME = {"eth3d": ("ETH3D all", "ETH3D 全部"), "eth3d_indoor": ("ETH3D indoor", "ETH3D 室内"),
           "eth3d_outdoor": ("ETH3D outdoor", "ETH3D 室外"), "scannetppv2": ("ScanNet++ rooms", "ScanNet++ 房间")}


def ds_name(k):
    return tr(*DS_NAME[k])


# judged from the photos (sky / building exteriors vs halls, labs, corridors, an office)
ETH3D_INDOOR = {"delivery_area", "kicker", "office", "pipes", "relief", "relief_2", "terrains"}
MAIN = "eth3d_indoor"  # the headline dataset: unseen by every model and closest to "photos of a home"


def add_subsets(s, run_dir):
    """ETH3D indoor / outdoor subsets, aggregated exactly like the summary (nan-mean over sets)."""
    f = run_dir / "eth3d_per_set.jsonl"
    if not f.exists():
        return
    rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    for name, keep in (("eth3d_indoor", lambda sc: sc in ETH3D_INDOOR), ("eth3d_outdoor", lambda sc: sc not in ETH3D_INDOOR)):
        sub = [r for r in rows if keep(r["scene"])]
        if not sub:
            continue
        keys = [k for k in sub[0] if k != "scene"]
        agg = {"n_sets": len(sub), "n_scenes": len({r["scene"] for r in sub})}
        for k in keys:
            vals = np.array([r[k] for r in sub], dtype=float)
            agg[k] = None if np.all(np.isnan(vals)) else float(np.nanmean(vals))
        agg["latency_s_median"] = float(np.median([r["latency_s"] for r in sub]))
        s["datasets"][name] = agg


def load_dense(sub="dense_n_view"):
    out = {}
    for f in sorted((RES / sub).glob("*/*v/summary.json")):
        s = json.loads(f.read_text())
        add_subsets(s, f.parent)
        out[(s["model"], s["num_views"])] = s
    return out


# ---------------------------------------------------------------- shared chart chrome
def fig_axes(t, w, h, ncols=1, wspace=0.08, left=0.2, right=0.97, top=0.78, bottom=0.12, widths=None,
             left_px=None, top_px=None, bottom_px=None, right_px=None):
    """Margins may be given in pixels (left_px / top_px / bottom_px / right_px) so they don't change with figure size."""
    left = left_px / w if left_px else left
    right = 1 - right_px / w if right_px else right
    top = 1 - top_px / h if top_px else top
    bottom = bottom_px / h if bottom_px else bottom
    fig, axs = plt.subplots(1, ncols, figsize=(w / 100, h / 100), dpi=100, sharey=True,
                            gridspec_kw=dict(wspace=wspace, width_ratios=widths))
    fig.patch.set_facecolor(t["bg"])
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    axs = np.atleast_1d(axs)
    for ax in axs:
        ax.set_facecolor(t["bg"])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(colors=t["ink2"], labelsize=9.5, length=0, pad=6)
        ax.grid(axis="x", color=t["grid"], lw=0.8)
        ax.set_axisbelow(True)
    return fig, axs


def heading(fig, t, title, sub):
    h = fig.get_figheight() * 100
    fig.text(0.02, 1 - 16 / h, title, fontsize=15, fontweight="bold", color=t["ink"], va="top")
    fig.text(0.02, 1 - 46 / h, sub, fontsize=10, color=t["ink2"], va="top")


def panel_title(ax, t, s):
    ax.set_title(s, loc="left", fontsize=10.5, color=t["ink"], fontweight="bold", pad=10)


def legend_keys(fig, t, items, y_px=None):
    """Legend row under the subtitle: coloured mark + text in ink (never in the series colour)."""
    from matplotlib.lines import Line2D

    h = fig.get_figheight() * 100
    y = 1 - (78 if y_px is None else y_px) / h
    handles = [Line2D([], [], marker=kw.get("marker", "o"), color=c, markerfacecolor=kw.get("face", c), ms=8,
                      mew=1.6, linestyle="none") for _, c, kw in items]
    fig.legend(handles, [lbl for lbl, _, _ in items], loc="upper left", bbox_to_anchor=(0.012, y), ncol=len(items),
               frameon=False, fontsize=9.5, labelcolor=t["ink2"], handletextpad=0.3, columnspacing=1.6,
               borderaxespad=0)


def hbar(ax, y, x0, w, color, h=0.42, round_end=True, z=3):
    """Horizontal bar, square at the baseline and 4 px rounded at the data end.  Call after the limits are set."""
    from matplotlib.patches import FancyBboxPatch, Rectangle

    if w <= 0:
        return
    fig = ax.figure
    pos = ax.get_position()
    dx = np.ptp(ax.get_xlim()) / (pos.width * fig.get_figwidth() * fig.dpi)
    dy = np.ptp(ax.get_ylim()) / (pos.height * fig.get_figheight() * fig.dpi)
    r = 4 * dx
    if round_end and w > 2 * r:
        ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    mutation_aspect=dy / dx, fc=color, ec="none", zorder=z))
        ax.add_patch(Rectangle((x0, y - h / 2), w - r, h, fc=color, ec="none", zorder=z))
    else:
        ax.add_patch(Rectangle((x0, y - h / 2), w, h, fc=color, ec="none", zorder=z))


def gap_px(ax, px=2):
    fig = ax.figure
    return px * np.ptp(ax.get_xlim()) / (ax.get_position().width * fig.get_figwidth() * fig.dpi)


def dot(ax, t, x, y, color, face=None, z=4):
    ax.plot([x], [y], "o", ms=8.5, color=color, mfc=face or color, mec=color if face else t["bg"],
            mew=1.6 if face else 1.8, zorder=z)


# ---------------------------------------------------------------- 1. accuracy overview (8 views)
def fig_accuracy(theme, prev, D):
    t = THEMES[theme]
    models = [m for m in NAMES if (m, 8) in D]
    if len(models) < 2:
        return
    models.sort(key=lambda m: D[(m, 8)]["datasets"][MAIN]["pose_auc_5"])
    y = np.arange(len(models))
    fig, axs = fig_axes(t, 1180, 190 + 46 * len(models), ncols=3, left_px=215, top_px=150, bottom_px=40, wspace=0.2)
    heading(fig, t, tr("Geometric accuracy of each model with 8 photos", "8 张照片时各模型的几何精度"),
            tr("5 photo sets per scene. Main reference: ETH3D indoor, unseen by every model, with phone-like views. "
               "ScanNet++ is 124° ultra-wide and in MapAnything's training data",
               "每个场景 5 组照片。ETH3D 室内对所有模型都是没见过的数据，视角接近手机，是主要参考；"
               "ScanNet++ 是 124° 超广角且在 MapAnything 的训练集里"))
    legend_keys(fig, t, [(ds_name(MAIN) + tr(" (7 scenes)", "（7 个场景）"), t["s"][0], {}),
                         (ds_name("scannetppv2") + tr(" (10, ultra-wide)", "（10 个，超广角）"), t["s"][1], {})])
    specs = [("pose_auc_5", tr("Pose AUC@5° (higher is better)", "相机位姿 AUC@5°（越高越好）"), 1, (0, 100), "{:.0f}"),
             ("shape_dist_rel_err", tr("Shape error (scale removed, lower is better)", "形状误差（去掉尺度后，越低越好）"),
              100, None, "{:.1f}%"),
             ("metric_dist_rel_err", tr("Measuring error (unaligned, lower is better)",
                                        "直接测距误差（不做任何对齐，越低越好）"), 100, None, "{:.1f}%")]
    for ax, (key, title, k, lim, f) in zip(axs, specs):
        panel_title(ax, t, title)
        vmax = 0
        for i, m in enumerate(models):
            d = D[(m, 8)]["datasets"]
            v = {ds: d[ds].get(key) for ds in (MAIN, "scannetppv2")}
            if key == "metric_dist_rel_err" and m not in METRIC:
                ax.text(0.02, i, tr("No metric scale, cannot measure", "无真实尺度，不能直接量"), color=t["ink2"],
                        fontsize=9, va="center",
                        transform=ax.get_yaxis_transform())
                continue
            vals = [x * k for x in v.values() if x is not None]
            if not vals:
                continue
            vmax = max(vmax, *vals)
            ax.plot([min(vals), max(vals)], [i, i], color=t["grid"], lw=2.5, zorder=2, solid_capstyle="round")
            for j, ds in enumerate(("scannetppv2", MAIN)):
                if v[ds] is not None:
                    dot(ax, t, v[ds] * k, i, t["s"][1 if ds == "scannetppv2" else 0])
            e = v[MAIN] * k
            ax.annotate(f.format(e), (e, i), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=8.5, color=t["ink"])
        if lim:
            ax.set_xlim(*lim)
        else:
            ax.set_xlim(0, max(vmax * 1.15, 1))
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}%"))
    axs[0].set_yticks(y, [NAMES[m] + (tr(" (metric)", "（米制）") if m in METRIC else "") for m in models], fontsize=10,
                      color=t["ink"])
    axs[0].set_ylim(-0.7, len(models) - 0.3)
    save(fig, OUT / "accuracy-8views", theme, prev)


# ---------------------------------------------------------------- 2. 4 vs 8 views
def fig_views(theme, prev, D):
    t = THEMES[theme]
    models = [m for m in NAMES if (m, 8) in D and (m, 4) in D]
    if len(models) < 2:
        return
    models.sort(key=lambda m: D[(m, 8)]["datasets"][MAIN]["pose_auc_5"])
    fig, axs = fig_axes(t, 1180, 190 + 46 * len(models), ncols=3, left_px=160, top_px=150, bottom_px=40, wspace=0.16)
    heading(fig, t, tr("From 4 to 8 photos: accuracy barely changes, time doubles", "照片从 4 张加到 8 张：精度变化不大，耗时翻倍"),
            tr("ETH3D indoor, 7 scenes; hollow = 4 photos, filled = 8 photos; time = median of one inference on the "
               "Mac GPU, fp32", "ETH3D 室内 7 个场景，空心 = 4 张，实心 = 8 张；耗时为 Mac GPU、fp32 下一次推理的中位数"))
    legend_keys(fig, t, [(tr("4 photos", "4 张"), t["s"][0], {"face": t["bg"]}), (tr("8 photos", "8 张"), t["s"][0], {})])
    panels = [("pose_auc_5", tr("Pose AUC@5° (higher is better)", "相机位姿 AUC@5°（越高越好）"), 1),
              ("shape_dist_rel_err", tr("Shape error (lower is better)", "形状误差（越低越好）"), 100),
              ("latency_s_median", tr("Time per inference (s)", "一次推理耗时（秒）"), 1)]
    for ax, (key, title, k) in zip(axs, panels):
        panel_title(ax, t, title)
        for i, m in enumerate(models):
            a = D[(m, 4)]["datasets"][MAIN][key] * k
            b = D[(m, 8)]["datasets"][MAIN][key] * k
            ax.plot([a, b], [i, i], color=t["grid"], lw=2.5, zorder=2, solid_capstyle="round")
            dot(ax, t, a, i, t["s"][0], face=t["bg"])
            dot(ax, t, b, i, t["s"][0])
            if key == "latency_s_median":
                ax.annotate(f"{a:.1f} → {b:.1f} s", (max(a, b), i), xytext=(10, 0), textcoords="offset points",
                            va="center", fontsize=9, color=t["ink2"])
        if key == "pose_auc_5":
            ax.set_xlim(0, 100)
        elif key == "latency_s_median":
            ax.set_xlim(0, 11)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g} s"))
        else:
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}%"))
            ax.set_xlim(0, None)
    axs[0].set_yticks(range(len(models)), [NAMES[m] for m in models], fontsize=10, color=t["ink"])
    axs[0].set_ylim(-0.7, len(models) - 0.3)
    save(fig, OUT / "views-4-vs-8", theme, prev)


# ---------------------------------------------------------------- 3. speed vs accuracy
def fig_speed_accuracy(theme, prev, D, S):
    t = THEMES[theme]
    pts = []
    for m in NAMES:
        if (m, 8) in D and (m, 8) in S.get("fp32", {}):
            lat = S["fp32"][(m, 8)]["datasets"]["scannetppv2"]["latency_s_median"]
            pts.append((m, lat, D[(m, 8)]["datasets"][MAIN]["pose_auc_5"]))
    if len(pts) < 3:
        return
    fig, axs = fig_axes(t, 1000, 600, left_px=80, right=0.84, top_px=120, bottom_px=60)
    ax = axs[0]
    ax.grid(axis="y", color=t["grid"], lw=0.8)
    # x is time (left = faster), y is accuracy (up = better): the best corner is the top left
    heading(fig, t, tr("Speed vs accuracy: top left is best", "速度与精度：左上角最好"),
            tr("X axis: one inference on 8 photos (Mac GPU, fp32, nothing else running); y axis: ETH3D indoor pose AUC@5°",
               "横轴：8 张照片一次推理耗时（Mac GPU，fp32，机器上无其他任务）；纵轴：ETH3D 室内位姿 AUC@5°"))
    legend_keys(fig, t, [(tr("Outputs metric scale", "能输出真实尺度（米制）"), t["s"][0], {}),
                         (tr("Relative scale only", "只有相对尺度"), t["muted"], {})])
    # pairs that sit on top of each other: one label above, one below
    nudge = {"mapanything_apache": (8, 9), "mapanything": (8, -14), "worldmirror": (8, 10), "vggt": (9, -1),
             "pi3": (-9, 0)}
    for m, x, yv in pts:
        c = t["s"][0] if m in METRIC else t["muted"]
        dot(ax, t, x, yv, c, z=5)
        dx, dy = nudge.get(m, (8, 0))
        ax.annotate(NAMES[m], (x, yv), xytext=(dx, dy), textcoords="offset points", va="center",
                    ha="right" if dx < 0 else "left", fontsize=9.5, color=t["ink"])
    ax.set_xlim(0, max(p[1] for p in pts) * 1.25)
    ax.set_ylim(0, 100)
    ax.set_xlabel(tr("Inference time (s, further left is faster)", "推理耗时（秒，越左越快）"), color=t["ink2"], fontsize=9.5)
    ax.set_ylabel(tr("Pose AUC@5° (higher is better)", "位姿 AUC@5°（越高越好）"), color=t["ink2"], fontsize=9.5)
    save(fig, OUT / "speed-vs-accuracy", theme, prev)


# ---------------------------------------------------------------- 4. fp32 vs bf16
def fig_precision(theme, prev, S):
    t = THEMES[theme]
    models = [m for m in NAMES if (m, 8) in S.get("fp32", {}) and (m, 8) in S.get("bf16", {})]
    if len(models) < 2:
        return
    lat = {p: {m: S[p][(m, 8)]["datasets"]["scannetppv2"]["latency_s_median"] for m in models} for p in S}
    models.sort(key=lambda m: -lat["fp32"][m])
    fig, axs = fig_axes(t, 1000, 160 + 44 * len(models), left_px=160, right=0.92, top_px=120, bottom_px=40)
    ax = axs[0]
    heading(fig, t, tr("How much faster half precision (bf16) is on the Mac GPU", "半精度（bf16）在 Mac GPU 上快多少"),
            tr("One inference on 8 photos (ScanNet++, 2 sets per room); accuracy barely changes (see tables). "
               "Pi3 not shown: SVD on MPS is fp32-only",
               "8 张照片一次推理耗时（ScanNet++，每个房间 2 组）；精度几乎不变，见正文表格。"
               "Pi3 不支持：MPS 上的 SVD 只能用 fp32"))
    legend_keys(fig, t, [(tr("fp32 (default)", "fp32（默认）"), t["muted"], {}),
                         (tr("bf16 mixed precision (autocast)", "bf16 自动混合精度"), t["s"][0], {})])
    for i, m in enumerate(models):
        a, b = lat["fp32"][m], lat["bf16"][m]
        ax.plot([a, b], [i, i], color=t["grid"], lw=2.5, zorder=2, solid_capstyle="round")
        dot(ax, t, a, i, t["muted"])
        dot(ax, t, b, i, t["s"][0])
        ax.annotate(f"{a / b:.1f}×", (max(a, b), i), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=9.5, color=t["ink"])
    ax.set_yticks(range(len(models)), [NAMES[m] for m in models], fontsize=10, color=t["ink"])
    ax.set_ylim(-0.7, len(models) - 0.3)
    ax.set_xlim(0, max(lat["fp32"].values()) * 1.15)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g} s"))
    save(fig, OUT / "fp32-vs-bf16", theme, prev)


# ---------------------------------------------------------------- 5. CPU vs GPU, whole pipeline
def load_device():
    O = RES / "demo_95b9971d01" / "device_compare"
    rows = []
    for tag, label in [("mpsbf16", tr("Mac GPU · bf16 (deploy default)", "Mac GPU · bf16（部署默认）")),
                       ("mps", "Mac GPU · fp32"),
                       ("cpu2", tr("CPU · 2 threads (default)", "CPU · 2 线程（默认）")),
                       ("cpu6", tr("CPU · 6 threads", "CPU · 6 线程")),
                       ("cpu12", tr("CPU · 12 threads", "CPU · 12 线程")),
                       ("cpu12me", tr("CPU · 12 threads + low-memory mode", "CPU · 12 线程 + 低内存模式"))]:
        try:
            m = json.loads((O / f"recon_{tag}" / "meta.json").read_text())
            lt = json.loads((O / f"layout_{tag}" / "summary.json").read_text())["timing"]
        except FileNotFoundError:
            continue
        rows.append(dict(tag=tag, label=label, recon=float(np.mean(m["inference_s_all_runs"][1:] or
                                                                   m["inference_s_all_runs"])),
                         layout=lt["layout_s"], mem=m["peak_mem_gb"], mem_layout=lt["peak_mem_gb"]))
    return rows


def fig_device(theme, prev, rows):
    t = THEMES[theme]
    if len(rows) < 2:
        return
    rows = rows[::-1]
    fig, axs = fig_axes(t, 1180, 190 + 46 * len(rows), ncols=2, left_px=tr(280, 225),  # English labels are longer
                        top_px=150, bottom_px=40, wspace=0.12, widths=[1.6, 1])
    heading(fig, t, tr("Same pipeline: Mac GPU vs CPU only", "同一条流水线：Mac GPU 与纯 CPU"),
            tr("8 photos → MapAnything-Apache → SpatialLM → fit check; not counting model loading, done once at startup "
               "(about 11 s)", "8 张照片 → MapAnything-Apache → SpatialLM → 摆放检查；不含只在启动时加载一次的模型（约 11 s）"))
    legend_keys(fig, t, [(tr("Reconstruction (MapAnything-Apache)", "重建（MapAnything-Apache）"), t["s"][0],
                          {"marker": "s"}),
                         (tr("Layout (SpatialLM)", "布局（SpatialLM）"), t["s"][1], {"marker": "s"})])
    for ax in axs:
        ax.set_ylim(-0.6, len(rows) - 0.4)
    ax = axs[0]
    panel_title(ax, t, tr("Time (s)", "耗时（秒）"))
    ax.set_xlim(0, max(r["recon"] + r["layout"] for r in rows) * 1.15)
    g = gap_px(ax)
    for i, r in enumerate(rows):
        hbar(ax, i, 0, r["recon"], t["s"][0], round_end=False)
        hbar(ax, i, r["recon"] + g, r["layout"] - g, t["s"][1])
        tot = r["recon"] + r["layout"]
        ax.text(tot + 0.8, i, f"{tot:.0f} s", va="center", fontsize=9.5, color=t["ink"])
    ax = axs[1]
    panel_title(ax, t, tr("Peak memory, reconstruction step (GB)", "重建这一步的峰值内存（GB）"))
    ax.set_xlim(0, max(r["mem"] for r in rows) * 1.25)
    for i, r in enumerate(rows):
        hbar(ax, i, 0, r["mem"], t["s"][0])
        ax.text(r["mem"] + 0.4, i, f"{r['mem']:.1f}", va="center", fontsize=9.5, color=t["ink"])
    axs[0].set_yticks(range(len(rows)), [r["label"] for r in rows], fontsize=10, color=t["ink"])
    save(fig, OUT / "cpu-vs-gpu", theme, prev)


# ---------------------------------------------------------------- 6. SpatialLM F1
def parse_eval(path):
    out = {}
    if not Path(path).exists():
        return out
    for line in Path(path).read_text().splitlines():
        m = re.match(r"\|\s*([a-z][a-z _]*?)\s*\|\s*([0-9.]+|--)\s*\|\s*([0-9.]+|--)\s*\|", line)
        if m and m.group(2) != "--":
            out[m.group(1)] = float(m.group(2))
    return out


def fig_spatiallm(theme, prev):
    t = THEMES[theme]
    A = parse_eval(RES / "spatiallm" / "eval_full.txt")
    B = parse_eval(RES / "spatiallm" / "eval_full_greedy.txt")
    if not A:
        return
    keep = ["wall", "door", "window", "bed", "sofa", "wardrobe", "nightstand", "dining table", "coffee table",
            "tv cabinet", "chair", "cabinet", "carpet", "curtain", "chandelier", "painting"]
    cn = {"wall": "墙", "door": "门", "window": "窗", "bed": "床", "sofa": "沙发", "wardrobe": "衣柜",
          "nightstand": "床头柜", "dining table": "餐桌", "coffee table": "茶几", "tv cabinet": "电视柜", "chair": "椅子",
          "cabinet": "柜子", "carpet": "地毯", "curtain": "窗帘", "chandelier": "吊灯", "painting": "挂画"}
    label = (lambda c: cn[c]) if LANG == "zh" else (lambda c: "TV cabinet" if c == "tv cabinet" else c.capitalize())
    cats = [c for c in keep if c in A][::-1]
    fig, axs = fig_axes(t, 1000, 150 + 34 * len(cats), left_px=tr(110, 90), right=0.95, top_px=120, bottom_px=40)
    ax = axs[0]
    heading(fig, t, tr("SpatialLM detection F1 on 107 test rooms (IoU ≥ 0.25)",
                       "SpatialLM 在 107 个测试房间上的识别 F1（IoU ≥ 0.25）"),
            tr("Official test set and evaluation script; hollow dots are the official README values, a check that the "
               "Mac port runs correctly", "官方测试集与官方评测脚本；空心点是官方 README 报告值，用来检验 Mac 移植是否跑对"))
    Of = RES / "spatiallm" / "official_readme_f1.json"
    O = json.loads(Of.read_text())["f1_025"] if Of.exists() else {}
    items = [(tr("This Mac · official random sampling", "本机 Mac · 官方随机采样"), t["s"][0], {})] + \
        ([(tr("This Mac · greedy decoding", "本机 Mac · 贪心解码"), t["s"][1], {})] if B else []) + \
        ([(tr("Official README values (CUDA)", "官方 README 报告值（CUDA）"), t["s"][2], {"face": t["bg"]})] if O else [])
    legend_keys(fig, t, items)
    for i, c in enumerate(cats):
        vs = [A[c] * 100] + ([B[c] * 100] if c in B else []) + ([O[c] * 100] if c in O else [])
        if c in O:
            dot(ax, t, O[c] * 100, i, t["s"][2], face=t["bg"], z=3)
        ax.plot([min(vs), max(vs)], [i, i], color=t["grid"], lw=2.5, zorder=2, solid_capstyle="round")
        if c in B:
            dot(ax, t, B[c] * 100, i, t["s"][1])
        dot(ax, t, A[c] * 100, i, t["s"][0])
        ax.annotate(f"{A[c] * 100:.0f}", (A[c] * 100, i), xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=8.5, color=t["ink"])
        if i == len(cats) - 3:  # separator between layout and furniture
            pass
    ax.axhline(len(cats) - 3.5, color=t["axis"], lw=0.8)
    ax.set_yticks(range(len(cats)), [label(c) for c in cats], fontsize=10, color=t["ink"])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, len(cats) - 0.3)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}%"))
    save(fig, OUT / "spatiallm-f1", theme, prev)


# ---------------------------------------------------------------- 7. fit-check reliability
def fig_fit(theme, prev):
    t = THEMES[theme]
    f = RES / "fit_eval" / "occupancy" / "summary.json"
    if not f.exists():
        return
    S = json.loads(f.read_text())
    V, two = S["variants"], S["two_opinions"]
    rows = [  # label, accuracy, false fits, missed fits
        (tr("Obstacles = furniture\nboxes from SpatialLM", "SpatialLM 识别的家具当障碍"), V["spatiallm"]["overall"]),
        (tr("Obstacles = anything\nin the point cloud", "点云里有东西就当障碍"), V["occupancy"]["overall"]),
        (tr(f"Answer only when both\nagree ({two['confident_share']:.0%} of cases)",
            f"两者一致才回答（{two['confident_share']:.0%} 的情况）"),
         {"accuracy": two["accuracy_when_confident"], "false_fit_rate": two["false_fit_rate_when_confident"],
          "missed_fit_rate": two["missed_fit_rate_when_confident"]}),
    ][::-1]
    base = V["spatiallm"]["overall"]["majority_baseline"]
    head = tr(140, 120)  # the English subtitle takes two lines
    fig, axs = fig_axes(t, 1180, head + 50 + 56 * len(rows), ncols=3, left_px=250, top_px=head, bottom_px=40,
                        wspace=0.16)
    heading(fig, t, tr("“Does it fit?”: add the point cloud as a second opinion to SpatialLM's furniture",
                       "“放得下吗”：只靠 SpatialLM 认家具不够，加上点云做第二意见"),
            tr(f"{S['n_scenes']} test rooms × 5 furniture items, judged against the human-annotated layout; parameters "
               f"tuned only on 30 other rooms.\nDashed line: accuracy from always guessing each item's more common "
               f"answer ({base:.0%})",
               f"{S['n_scenes']} 个测试房间 × 5 种家具，以人工标注布局上的判断为准；参数只在另外 30 个房间上调过。"
               f"虚线：每种家具都猜更常见的答案能达到的正确率（{base:.0%}）"))
    specs = [("accuracy", tr("Accuracy (higher is better)", "判断正确率（越高越好）")),
             ("false_fit_rate", tr("Wrong “fits” (lower is better)", "其实放不下，却说放得下（越低越好）")),
             ("missed_fit_rate", tr("Wrong “does not fit” (lower is better)", "其实放得下，却说放不下（越低越好）"))]
    for ax, (k, title) in zip(axs, specs):
        panel_title(ax, t, title)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlim(0, 100 if k == "accuracy" else 40)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}%"))
        if k == "accuracy":
            ax.axvline(base * 100, color=t["ink2"], lw=1.2, ls=(0, (3, 3)), zorder=1)
        for i, (_, o) in enumerate(rows):
            x = o[k] * 100
            hbar(ax, i, 0, x, t["s"][0] if i == 0 else t["axis"])  # highlight the recommended answer
            ax.text(x + 1.2, i, f"{x:.0f}%", va="center", fontsize=9.5, color=t["ink"], zorder=4,
                    fontweight="bold" if i == 0 else "normal",
                    bbox=dict(boxstyle="square,pad=0.15", fc=t["bg"], ec="none"))  # hides the baseline behind the text
    axs[0].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=10, color=t["ink"])
    save(fig, OUT / "fit-reliability", theme, prev)


# ---------------------------------------------------------------- 8. room size vs laser scan
def fig_room_size(theme, prev):
    t = THEMES[theme]
    f, fa = RES / "room_size" / "summary.json", RES / "room_size_ar" / "summary.json"
    if not f.exists():
        return
    R = json.loads(f.read_text())["rooms"]
    A = {r["room"]: r for r in json.loads(fa.read_text())["rooms"]} if fa.exists() else {}
    R.sort(key=lambda r: r["gt"]["extent_m"][0] * r["gt"]["extent_m"][1])
    fig, axs = fig_axes(t, 1180, 230 + 40 * len(R), ncols=3, left_px=205, top_px=170, bottom_px=40, wspace=0.14,
                        right_px=95)
    heading(fig, t, tr("Room size vs laser scan: with phone AR camera poses, the median side error drops from 14 cm to 4 cm",
                       "房间尺寸 vs 激光扫描：加上手机 AR 的相机位姿后，边长误差中位从 14 cm 降到 4 cm") if A else
            tr("Room size vs laser-scan ground truth", "房间尺寸 vs 激光扫描真值"),
            tr(f"{len(R)} real rooms, 16 photos each → MapAnything-Apache → SpatialLM layout; error = estimate − laser "
               "measurement (cm).\nAR poses simulated with ground truth (no real AR drift); rightmost column: overall "
               "scale error from the camera positions, photos only",
               f"{len(R)} 个真实房间，每个 16 张照片 → MapAnything-Apache → SpatialLM 布局；误差 = 估计值 − 激光实测（厘米）。\n"
               "AR 位姿用真值模拟（没有真实 AR 的漂移）；最右一列：只给照片时，由相机位置算出的整体尺度误差"))
    legend_keys(fig, t, [(tr("Long side", "长边"), t["s"][0], {}), (tr("Short side", "短边"), t["s"][0], {"face": t["bg"]}),
                         (tr("Ceiling height: photos only", "层高：只给照片"), t["s"][2], {"face": t["bg"]}),
                         (tr("Ceiling height: + AR poses", "层高：+ AR 位姿"), t["s"][2], {})], y_px=106)
    specs = [("images", tr("Photos only: long / short side", "只给照片：长 / 短边")),
             ("ar", tr("+ AR poses: long / short side", "+ AR 位姿：长 / 短边")), ("ceiling", tr("Ceiling height", "层高"))]
    lim = 0
    for r in R:
        for x in (r, A.get(r["room"])):
            if x:
                e = x["err"]["layout"]
                lim = max(lim, abs(e["long_m"]), abs(e["short_m"]), abs(e["ceiling_m"]))
    lim = min(max(lim * 100 * 1.1, 10), 150)
    for ax, (k, title) in zip(axs, specs):
        panel_title(ax, t, title)
        ax.axvline(0, color=t["ink2"], lw=1.5, ls=(0, (6, 4)), zorder=1)
        for i, r in enumerate(R):
            ar = A.get(r["room"])
            if k == "ceiling":
                a = r["err"]["layout"]["ceiling_m"] * 100
                b = ar["err"]["layout"]["ceiling_m"] * 100 if ar else None
                if b is not None:
                    ax.plot([np.clip(min(a, b), -lim, lim), np.clip(max(a, b), -lim, lim)], [i, i], color=t["grid"],
                            lw=2.5, zorder=2, solid_capstyle="round")
                    dot(ax, t, np.clip(b, -lim, lim), i, t["s"][2])
                dot(ax, t, np.clip(a, -lim, lim), i, t["s"][2], face=t["bg"])
                cs = r.get("camera_scale")
                if cs:
                    ax.annotate(f"{(cs - 1) * 100:+.1f}%", (1.0, i), xycoords=("axes fraction", "data"), xytext=(14, 0),
                                textcoords="offset points", va="center", ha="left", fontsize=9.5,
                                color=t["ink"] if abs(cs - 1) > 0.05 else t["ink2"],
                                fontweight="bold" if abs(cs - 1) > 0.05 else "normal")
                continue
            x = r if k == "images" else ar
            if not x:
                continue
            a, b = x["err"]["layout"]["long_m"] * 100, x["err"]["layout"]["short_m"] * 100
            ax.plot([np.clip(min(a, b), -lim, lim), np.clip(max(a, b), -lim, lim)], [i, i], color=t["grid"], lw=2.5,
                    zorder=2, solid_capstyle="round")
            dot(ax, t, np.clip(b, -lim, lim), i, t["s"][0], face=t["bg"])
            dot(ax, t, np.clip(a, -lim, lim), i, t["s"][0])
        ax.set_xlim(-lim, lim)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+g}" if x else "0"))
    label = lambda r: (tr("ETH3D office", "ETH3D 办公室") if r["dataset"] == "eth3d" else
                       "ScanNet++ " + r["room"].split("_", 1)[1][:6]) + \
        f"  {r['gt']['extent_m'][0]:.1f}×{r['gt']['extent_m'][1]:.1f} m"
    axs[2].annotate(tr("Overall\nscale", "整体尺度"), (1.0, 1.0), xycoords="axes fraction", xytext=(14, 12), textcoords="offset points",
                    ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=t["ink"])
    axs[0].set_yticks(range(len(R)), [label(r) for r in R], fontsize=9.5, color=t["ink"])
    axs[0].set_ylim(-0.7, len(R) - 0.3)
    save(fig, OUT / "room-size-vs-laser", theme, prev)


# ---------------------------------------------------------------- field-of-view control experiment
def fig_fov(theme, prev, D, F):
    t = THEMES[theme]
    models = [m for m in NAMES if (m, 8) in F and (m, 8) in D]
    if len(models) < 2:
        return
    models.sort(key=lambda m: D[(m, 8)]["datasets"]["scannetppv2"]["pose_auc_5"])
    fig, axs = fig_axes(t, 1180, 215 + 56 * len(models), ncols=2, left_px=160, top_px=165, bottom_px=40, wspace=0.14)
    heading(fig, t, tr("Cropping 124° ultra-wide photos to 85°: DA3 recovers, MapAnything-Apache collapses",
                       "把 124° 超广角照片裁成 85°：DA3 回到 ETH3D 的水平，MapAnything-Apache 却崩了"),
            tr("ScanNet++, 10 rooms × 5 sets × 8 photos; the same photos center-cropped at full resolution to 85° "
               "horizontal (as in ETH3D),\nintrinsics and depth ground truth cropped to match; cropping also reduces "
               "the overlap between photos",
               "ScanNet++ 10 个房间 × 5 组 × 8 张，同样的照片在原分辨率下居中裁成水平 85°（与 ETH3D 相同），内参与深度真值同步裁剪；\n"
               "裁剪也让照片之间的重叠变少"))
    legend_keys(fig, t, [(tr("Original 124°", "原图 124°"), t["s"][0], {"face": t["bg"]}),
                         (tr("Cropped to 85°", "裁成 85°"), t["s"][0], {}),
                         (tr("Same model on ETH3D indoor (85°, reference)", "同一模型在 ETH3D 室内（85°，参照）"), t["s"][1],
                          {"marker": "D"})], y_px=96)
    panels = [("pose_auc_5", tr("Pose AUC@5° (higher is better)", "相机位姿 AUC@5°（越高越好）")),
              ("ray_dirs_err_deg", tr("Ray error (°, lower is better)", "射线方向误差（°，越低越好）"))]
    for ax, (key, title) in zip(axs, panels):
        panel_title(ax, t, title)
        for i, m in enumerate(models):
            a = D[(m, 8)]["datasets"]["scannetppv2"][key]
            b = F[(m, 8)]["datasets"]["scannetppv2"][key]
            e = D[(m, 8)]["datasets"][MAIN][key]
            ax.plot([a, b], [i, i], color=t["grid"], lw=2.5, zorder=2, solid_capstyle="round")
            ax.plot([e], [i - 0.3], "D", ms=6.5, color=t["s"][1], mec=t["bg"], mew=1.4, zorder=3)
            dot(ax, t, a, i, t["s"][0], face=t["bg"])
            dot(ax, t, b, i, t["s"][0])
            fmt = (lambda v: f"{v:.0f}") if key == "pose_auc_5" else (lambda v: f"{v:.1f}°")
            ax.annotate(f"{fmt(a)} → {fmt(b)}", (max(a, b), i), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=9, color=t["ink2"])
        if key == "pose_auc_5":
            ax.set_xlim(0, 112)
            ax.set_xticks(range(0, 101, 20))
        else:
            hi = max(max(D[(m, 8)]["datasets"]["scannetppv2"][key], F[(m, 8)]["datasets"]["scannetppv2"][key])
                     for m in models)
            ax.set_xlim(0, hi * 1.3)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}°"))
    axs[0].set_yticks(range(len(models)), [NAMES[m] for m in models], fontsize=10, color=t["ink"])
    axs[0].set_ylim(-0.75, len(models) - 0.4)
    save(fig, OUT / "fov-crop", theme, prev)



# ---------------------------------------------------------------- extra inputs: where the metric scale can come from
def fig_inputs(theme, prev, D, C, P):
    t = THEMES[theme]
    rows = [(tr("MapAnything-Apache\nphotos only", "MapAnything-Apache\n只给照片"), D.get(("mapanything_apache", 8))),
            (tr("MapAnything-Apache\n+ intrinsics (EXIF focal length)", "MapAnything-Apache\n+ 内参（EXIF 焦距）"),
             C.get(("mapanything_apache", 8))),
            (tr("MapAnything-Apache\n+ intrinsics + metric poses (AR)", "MapAnything-Apache\n+ 内参 + 米制位姿（AR）"),
             P.get(("mapanything_apache", 8))),
            (tr("DA3-Nested (non-commercial)\nphotos only, for reference", "DA3-Nested（非商用）\n只给照片，参照"),
             D.get(("da3_nested", 8)))]
    rows = [r for r in rows if r[1]]
    if len(rows) < 3:
        return
    rows = rows[::-1]  # first row on top
    fig, axs = fig_axes(t, 1180, 215 + 62 * len(rows), ncols=2, left_px=250, top_px=150, bottom_px=40, wspace=0.14)
    heading(fig, t, tr("With photos only, measurements are off; adding phone AR camera poses halves the measuring error",
                       "只给照片量不准；加上手机 AR 的相机位姿，测距误差减半"),
            tr("8 photos, 5 sets per scene. Intrinsics and poses are ground truth: real phone EXIF focal lengths and AR "
               "tracking have errors, so this is an upper bound",
               "8 张照片，每个场景 5 组。内参、位姿用的是真值：真实手机的 EXIF 焦距和 AR 跟踪会有误差，这里是上限"))
    legend_keys(fig, t, [(ds_name(MAIN) + tr(" (7 scenes, unseen)", "（7 个场景，没见过）"), t["s"][0], {}),
                         (ds_name("scannetppv2") + tr(" (10, same source as the training data)", "（10 个，训练数据同源）"),
                          t["s"][1], {})])
    specs = [("pose_auc_5", tr("Pose AUC@5° (higher is better)", "相机位姿 AUC@5°（越高越好）"), 1, "{:.0f}"),
             ("metric_dist_rel_err", tr("Measuring error (unaligned, lower is better)",
                                        "直接测距误差（不做任何对齐，越低越好）"), 100, "{:.1f}%")]
    for ax, (key, title, k, f) in zip(axs, specs):
        panel_title(ax, t, title)
        vmax = 0
        for i, (_, s) in enumerate(rows):
            v = {ds: s["datasets"][ds][key] * k for ds in (MAIN, "scannetppv2")}
            vmax = max(vmax, *v.values())
            ax.plot([min(v.values()), max(v.values())], [i, i], color=t["grid"], lw=2.5, zorder=2,
                    solid_capstyle="round")
            dot(ax, t, v["scannetppv2"], i, t["s"][1])
            dot(ax, t, v[MAIN], i, t["s"][0])
            ax.annotate(f.format(v[MAIN]), (v[MAIN], i), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=8.5, color=t["ink"])
        if key == "pose_auc_5":
            ax.set_xlim(0, 105)
        else:
            ax.set_xlim(0, vmax * 1.15)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}%"))
    axs[0].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9.5, color=t["ink"])
    axs[0].set_ylim(-0.6, len(rows) - 0.4)
    save(fig, OUT / "extra-inputs", theme, prev)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "zh", "both"], default="both",
                    help="en -> docs/figures/, zh -> docs/figures/zh/ (default: both)")
    ap.add_argument("--preview", help="also write PNG previews to PREVIEW/en/ and PREVIEW/zh/")
    a = ap.parse_args()
    D = load_dense()
    S = {p: load_dense(f"dense_n_view_speed_{p}") for p in ("fp32", "bf16")}
    F = load_dense("dense_n_view_fov85")
    C, P = load_dense("dense_n_view_calib"), load_dense("dense_n_view_posed")
    for LANG in (["en", "zh"] if a.lang == "both" else [a.lang]):
        OUT = FIGS if LANG == "en" else FIGS / "zh"
        OUT.mkdir(parents=True, exist_ok=True)
        prev = None
        if a.preview:
            prev = Path(a.preview) / LANG
            prev.mkdir(parents=True, exist_ok=True)
        dev = load_device()  # row labels are in LANG
        for th in ("light", "dark"):
            fig_accuracy(th, prev, D)
            fig_views(th, prev, D)
            fig_speed_accuracy(th, prev, D, S)
            fig_precision(th, prev, S)
            fig_device(th, prev, dev)
            fig_spatiallm(th, prev)
            fig_fit(th, prev)
            fig_room_size(th, prev)
            fig_fov(th, prev, D, F)
            fig_inputs(th, prev, D, C, P)
        print(f"figures ({LANG}) ->", OUT.relative_to(ROOT), sorted(p.name for p in OUT.glob("*.svg")))
