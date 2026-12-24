"""Floor plan of deploy/homeplan.py -> SVG drawing with room names, areas and side lengths."""

from html import escape

import numpy as np
from shapely.geometry import Polygon

INK, FILL, WINDOW, DOOR, TEXT, UNSEEN = "#2b2f36", "#f6f7f9", "#257de0", "#f47230", "#555b66", "#c9cdd4"


def plan_svg(H, px=70, margin=50, names=None, title=None):
    """H: result of home_plan(); px: pixels per meter; names: {room name: label}."""
    e = np.concatenate([np.diff(np.vstack([r["polygon"], r["polygon"][:1]]), axis=0) for r in H["rooms"]])
    th = np.angle((np.linalg.norm(e, axis=1) * np.exp(4j * np.arctan2(e[:, 1], e[:, 0]))).sum()) / 4  # main walls horizontal
    U = np.array([[np.cos(-th), -np.sin(-th)], [np.sin(-th), np.cos(-th)]])
    P = np.concatenate([w["outer"] for w in H["walls"]]) @ U.T
    lo, hi = P.min(0), P.max(0)
    W, h = (hi - lo) * px + 2 * margin
    W = max(W, margin + 2 * px + 190 + 115 * any(o.get("confirm") for o in H["openings"]) + 115 * bool(H.get("unseen")))  # room for the legend
    top = 34 if title else 0
    T = lambda p: np.c_[(np.asarray(p, float) @ U.T - lo)[:, 0] * px + margin, (hi - np.asarray(p, float) @ U.T)[:, 1] * px + margin + top]  # noqa: E731
    path = lambda p: "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in T(p)) + " Z"  # noqa: E731
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {h + top:.0f}" width="{W:.0f}" height="{h + top:.0f}" font-family="-apple-system, Helvetica, Arial, sans-serif">',
         '<rect width="100%" height="100%" fill="#ffffff"/>']
    if title:
        s.append(f'<text x="{margin}" y="28" font-size="17" font-weight="600" fill="{INK}">{escape(title)}</text>')
    for w in H["walls"]:
        s.append(f'<path d="{path(w["outer"])} {" ".join(path(q) for q in w["holes"])}" fill="{INK}" fill-rule="evenodd"/>')
    for u in H.get("unseen", []):  # enclosed by the home, but no photo shows it: shaft, closet, or a room that was skipped
        s.append(f'<path d="{path(u)}" fill="{UNSEEN}"/>')
    for r in H["rooms"]:
        s.append(f'<path d="{path(r["polygon"])}" fill="{FILL}"/>')
    for o in H["openings"]:
        c = WINDOW if o["kind"] == "window" else DOOR
        style = f'fill="#ffffff" stroke="{c}" stroke-width="2" stroke-dasharray="5 3"' if o.get("confirm") else f'fill="{c}"'
        s.append(f'<path d="{path(o["polygon"])}" {style}/>')
    for r in H["rooms"]:
        for q in r.get("partitions", []):
            (x0, y0), (x1, y1) = T(q)
            s.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{INK}" stroke-width="7"/>')
        p, q = Polygon(r["polygon"]), np.array(r["polygon"])
        c = T([p.representative_point().coords[0] if not p.contains(p.centroid) else p.centroid.coords[0]])[0]
        small = p.area < 3.5
        label = escape((names or {}).get(r["name"], r["name"]))
        s.append(f'<text x="{c[0]:.0f}" y="{c[1]:.0f}" font-size="{11 if small else 14}" text-anchor="middle" fill="{INK}" font-weight="600">{label}</text>')
        s.append(f'<text x="{c[0]:.0f}" y="{c[1] + (13 if small else 17):.0f}" font-size="{10 if small else 12}" text-anchor="middle" fill="{TEXT}">{p.area:.1f} m²{" ?" if r.get("check_size") else ""}</text>')
        A, B = q, np.roll(q, -1, 0)
        L = np.linalg.norm(B - A, axis=1)
        sg = np.sign(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
        for a, b, l in zip(A, B, L):  # length of every wall, written along its inner side
            if l < 0.9:
                continue
            n = np.array([-(b - a)[1], (b - a)[0]]) / l * sg
            m = T([(a + b) / 2 + n * 0.17])[0]
            if abs(m[0] - c[0]) < 38 and -16 < m[1] - c[1] < (22 if small else 26):
                continue  # would run into the room label
            d = T([b])[0] - T([a])[0]
            ang = np.degrees(np.arctan2(d[1], d[0]))
            ang = (ang + 90) % 180 - 90
            s.append(f'<text x="{m[0]:.0f}" y="{m[1]:.0f}" font-size="10" text-anchor="middle" dominant-baseline="central" fill="{TEXT}" transform="rotate({ang:.0f} {m[0]:.0f} {m[1]:.0f})">{l:.2f}</text>')
    y = h + top - 20
    s.append(f'<line x1="{margin}" x2="{margin + 2 * px}" y1="{y:.0f}" y2="{y:.0f}" stroke="{INK}" stroke-width="2"/><text x="{margin + 2 * px + 8}" y="{y + 4:.0f}" font-size="11" fill="{TEXT}">2 m</text>')
    s.append(f'<rect x="{margin + 2 * px + 50}" y="{y - 6:.0f}" width="14" height="9" fill="{WINDOW}"/><text x="{margin + 2 * px + 69}" y="{y + 3:.0f}" font-size="11" fill="{TEXT}">window</text>')
    s.append(f'<rect x="{margin + 2 * px + 125}" y="{y - 6:.0f}" width="14" height="9" fill="{DOOR}"/><text x="{margin + 2 * px + 144}" y="{y + 3:.0f}" font-size="11" fill="{TEXT}">door</text>')
    x = margin + 2 * px + 190
    if any(o.get("confirm") for o in H["openings"]):
        s.append(f'<rect x="{x}" y="{y - 6:.0f}" width="14" height="9" fill="#ffffff" stroke="{DOOR}" stroke-width="1.5" stroke-dasharray="3 2"/><text x="{x + 19}" y="{y + 3:.0f}" font-size="11" fill="{TEXT}">please confirm</text>')
        x += 115
    if H.get("unseen"):
        s.append(f'<rect x="{x}" y="{y - 6:.0f}" width="14" height="9" fill="{UNSEEN}"/><text x="{x + 19}" y="{y + 3:.0f}" font-size="11" fill="{TEXT}">not photographed</text>')
    return "\n".join(s) + "\n</svg>\n"


if __name__ == "__main__":
    import json
    import sys

    print(plan_svg(json.load(open(sys.argv[1]))))
