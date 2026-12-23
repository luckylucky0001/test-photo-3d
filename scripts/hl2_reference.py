"""IFC reference models of the HoloLens 2 apartments -> room polygons (data/hl2_apartments/<C|D>/reference.json).

    envs/detect/bin/python scripts/hl2_reference.py      # needs ifcopenshell (LGPL), used for this evaluation only
"""
import json
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

D = Path(__file__).resolve().parents[1] / "data/hl2_apartments"
s = ifcopenshell.geom.settings()
s.set("use-world-coords", True)
for a in "CD":
    f = ifcopenshell.open(str(D / f"apartment{a}_HL2_reference.ifc"))
    out = {"spaces": [], "doors": []}
    for t, k in (("IfcSpace", "spaces"), ("IfcDoor", "doors")):
        for e in f.by_type(t):
            g = ifcopenshell.geom.create_shape(s, e).geometry
            v, q = np.array(g.verts).reshape(-1, 3), np.array(g.faces).reshape(-1, 3)
            u = unary_union([p.buffer(1e-4) for p in (Polygon(v[i][:, :2]) for i in q) if p.area > 1e-6])
            u = max(getattr(u, "geoms", [u]), key=lambda p: p.area).simplify(0.004)
            out[k].append(dict(name=e.LongName if t == "IfcSpace" else e.Name, polygon=np.array(u.exterior.coords)[:-1].tolist(), z=[float(v[:, 2].min()), float(v[:, 2].max())]))
    (D / a / "reference.json").write_text(json.dumps(out))
    print(a, len(out["spaces"]), "rooms", len(out["doors"]), "doors")
