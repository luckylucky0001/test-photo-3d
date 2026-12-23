"""Photos of a furnished home built from a floor plan, with exact ground truth (Blender Cycles, runs on the Mac GPU).

    envs/blender/bin/python scripts/sim_render.py --plans data/sim/plans --out data/sim/homes [--only id,id]

Input  plans/<id>.json (scripts/sim_plans.py): height, rooms, walls, doors, windows as polygons in metres.
Output homes/<id>/<room>/*.jpg, ar_true.json (exact pose + intrinsics per photo), ar.json (the same with simulated AR
       tracking errors) and scene.json (furniture and cameras). The plan file itself is the ground truth.
Assets: CC0 (Poly Haven), scripts/sim_assets.py. Camera: 4:3, 67 deg horizontal, like a phone's 1x main camera.
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import bpy
import numpy as np
import shapely
from mathutils import Matrix, Vector
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "data" / "sim_assets"
W, H_PX, HFOV = 768, 576, math.radians(67)
WET = ("BATHROOM", "TOILET", "SHOWER", "WASH", "LAUNDRY")


# ------------------------------------------------------------ materials

def image_mat(name, tex, scale=1.0, rough=0.6, tint=None, mix=0.88):
    key = f"{name}"
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    m = bpy.data.materials.new(key)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    d = ASSETS / "textures" / tex
    co = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / scale,) * 3
    nt.links.new(co.outputs["Object"], mp.inputs["Vector"])
    im = nt.nodes.new("ShaderNodeTexImage")
    im.image = bpy.data.images.load(str(d / "diffuse.jpg"), check_existing=True)
    im.projection, im.projection_blend = "BOX", 0.1
    nt.links.new(mp.outputs["Vector"], im.inputs["Vector"])
    out = im.outputs["Color"]
    if tint is not None:
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type, mx.blend_type = "RGBA", "MIX"
        mx.inputs[0].default_value = mix
        nt.links.new(out, mx.inputs[6])
        mx.inputs[7].default_value = (*tint, 1)
        out = mx.outputs[2]
    nt.links.new(out, b.inputs["Base Color"])
    return m


def flat_mat(name, rgb, rough=0.5, metal=0.0, glass=False):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if glass:
        b.inputs["Alpha"].default_value = 0.12
    return m


# ------------------------------------------------------------ geometry

def polys(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 1e-4]


def prism(name, poly, z0, z1, mat):
    """Extrude a shapely polygon (holes allowed)."""
    for i, p in enumerate(polys(poly)):
        tris = [t for t in shapely.constrained_delaunay_triangles(p).geoms]
        vs, fs, idx = [], [], {}

        def vid(x, y, z):
            k = (round(x, 5), round(y, 5), round(z, 5))
            if k not in idx:
                idx[k] = len(vs)
                vs.append(k)
            return idx[k]

        for t in tris:
            c = list(t.exterior.coords)[:3]
            if Polygon(c).exterior.is_ccw is False:
                c = c[::-1]
            fs.append([vid(*q[:2], z1) for q in c])
            fs.append([vid(*q[:2], z0) for q in c[::-1]])
        for r in [p.exterior, *p.interiors]:
            c = list(r.coords)
            if r.is_ccw != (r is p.exterior):
                c = c[::-1]
            for a, b in zip(c[:-1], c[1:]):
                fs.append([vid(*a[:2], z0), vid(*b[:2], z0), vid(*b[:2], z1), vid(*a[:2], z1)])
        me = bpy.data.meshes.new(f"{name}{i}")
        me.from_pydata(vs, [], fs)
        me.materials.append(mat)
        ob = bpy.data.objects.new(f"{name}{i}", me)
        bpy.context.scene.collection.objects.link(ob)


def block(name, size, loc, yaw, mat, bevel=0.0):
    """Box with its centre-bottom at loc."""
    sx, sy, sz = size
    v = [(x * sx / 2, y * sy / 2, z * sz) for x in (-1, 1) for y in (-1, 1) for z in (0, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    ob.location, ob.rotation_euler = loc, (0, 0, yaw)
    bpy.context.scene.collection.objects.link(ob)
    if bevel:
        mod = ob.modifiers.new("b", "BEVEL")
        mod.width, mod.segments = bevel, 2
    return ob


MODEL = {}


def model(name):
    """(collection, size) of a Poly Haven model, imported once, standing on z = 0, centred in x / y."""
    if name in MODEL:
        return MODEL[name]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(ASSETS / "models" / name / f"{name}.gltf"))
    new = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()
    pts = np.array([o.matrix_world @ Vector(c) for o in new if o.type == "MESH" for c in o.bound_box])
    lo, hi = pts.min(0), pts.max(0)
    col = bpy.data.collections.new(name)
    root = bpy.data.objects.new(name + "_root", None)
    col.objects.link(root)
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
        if o.parent is None:
            o.parent = root
    root.location = (-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])
    MODEL[name] = (col, hi - lo)
    return MODEL[name]


def put_model(name, loc, yaw, scale=1.0):
    col, size = model(name)
    e = bpy.data.objects.new(name, None)
    e.instance_type, e.instance_collection = "COLLECTION", col
    e.location, e.rotation_euler, e.scale = loc, (0, 0, yaw), (scale,) * 3
    bpy.context.scene.collection.objects.link(e)
    return size * scale


# ------------------------------------------------------------ furnishing

class Room:
    def __init__(self, r, doors, windows, H, rng):
        self.poly, self.type, self.H, self.rng = Polygon(r["polygon"]).buffer(0), r["type"], H, rng
        self.used, self.items = [], []
        self.keep = [d.buffer(0.02).envelope.buffer(0.75) for d in doors if d.distance(self.poly) < 0.15]
        self.windows = [w for w in windows if w.distance(self.poly) < 0.4]
        c = list(self.poly.exterior.coords)
        if not self.poly.exterior.is_ccw:
            c = c[::-1]
        self.edges = [(np.array(a[:2]), np.array(b[:2])) for a, b in zip(c[:-1], c[1:]) if math.dist(a, b) > 0.35]

    def free(self, fp, tall):
        if not self.poly.buffer(0.02).contains(fp) or any(fp.intersects(k) for k in self.keep):
            return False
        if tall and any(fp.distance(w) < 0.25 for w in self.windows):
            return False
        return all(fp.intersection(u).area < 1e-3 for u in self.used)

    def wall_spot(self, w, d, tall=False, gap=0.03, tries=60, longest=False):
        """Footprint with its back against a wall: (centre, yaw); the item's back is its local +y side."""
        es = sorted(self.edges, key=lambda e: -np.linalg.norm(e[1] - e[0]))
        for k in range(tries):
            a, b = es[0] if longest and k < tries // 2 else self.rng.choice(es)
            L = np.linalg.norm(b - a)
            if L < w + 0.02:
                continue
            u = (b - a) / L
            n = np.array([-u[1], u[0]])  # inward for a counter-clockwise ring
            t = self.rng.choice([w / 2 + 0.02, L - w / 2 - 0.02, self.rng.uniform(w / 2, L - w / 2)])
            c = a + u * t + n * (d / 2 + gap)
            yaw = math.atan2(-n[1], -n[0]) - math.pi / 2  # local +y points at the wall
            fp = affinity.translate(affinity.rotate(box(-w / 2, -d / 2, w / 2, d / 2), yaw, (0, 0), use_radians=True), *c)
            if self.free(fp, tall):
                return c, yaw, fp
        return None

    def add_model(self, names, tall=False, **kw):
        n = self.rng.choice(names)
        _, s = model(n)
        spot = self.wall_spot(s[0], s[1], tall, **kw)
        if spot:
            c, yaw, fp = spot
            put_model(n, (*c, 0), yaw)
            self.used.append(fp)
            self.items.append({"name": n, "polygon": list(fp.exterior.coords)[:-1], "height": float(s[2])})
        return spot

    def add_block(self, name, w, d, h, mat, z=0.0, tall=False, bevel=0.01, **kw):
        spot = self.wall_spot(w, d, tall, **kw)
        if spot:
            c, yaw, fp = spot
            block(name, (w, d, h), (*c, z), yaw, mat, bevel)
            self.used.append(fp)
            self.items.append({"name": name, "polygon": list(fp.exterior.coords)[:-1], "height": h})
        return spot

    def centre_group(self, table, chairs):
        _, s = model(table)
        for _ in range(60):
            x0, y0, x1, y1 = self.poly.bounds
            c = np.array([self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)])
            yaw = self.rng.choice([0, math.pi / 2]) + self.base_yaw()
            fp = affinity.translate(affinity.rotate(box(-s[0] / 2, -s[1] / 2, s[0] / 2, s[1] / 2), yaw, (0, 0), use_radians=True), *c)
            if not self.free(fp.buffer(0.75), False):
                continue
            put_model(table, (*c, 0), yaw)
            self.used.append(fp.buffer(0.45))
            self.items.append({"name": table, "polygon": list(fp.exterior.coords)[:-1], "height": float(s[2])})
            R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
            for sx, sy, a in ((0, 1, 0), (0, -1, math.pi), (1, 0, -math.pi / 2), (-1, 0, math.pi / 2)):
                if self.rng.random() < 0.85:
                    p = c + R @ np.array([sx * (s[0] / 2 + 0.2), sy * (s[1] / 2 + 0.2)])
                    put_model(chairs, (*p, 0), yaw + a + self.rng.uniform(-0.3, 0.3))
            return True
        return False

    def base_yaw(self):
        a, b = max(self.edges, key=lambda e: np.linalg.norm(e[1] - e[0]))
        return math.atan2(*(b - a)[::-1])


SOFA, BED = ["Sofa_01", "sofa_02", "sofa_03"], ["GothicBed_01", "vintage_day_bed"]
CHAIR = ["ArmChair_01", "modern_arm_chair_01", "mid_century_lounge_chair"]
TALL = ["GothicCabinet_01", "vintage_cabinet_01", "wooden_bookshelf_worn", "drawer_cabinet", "Shelf_01", "wooden_display_shelves_01"]
LOW = ["modern_wooden_cabinet", "painted_wooden_cabinet", "GothicCommode_01", "ClassicConsole_01"]
SMALL = ["side_table_01", "ClassicNightstand_01", "Ottoman_01", "potted_plant_01", "potted_plant_02", "potted_plant_04"]
TABLE = ["WoodenTable_01", "round_wooden_table_01", "dining_table"]
SEAT = ["dining_chair_02", "painted_wooden_chair_01", "SchoolChair_01"]


def furnish(room, area, white, wood, dark, steel):
    r, t = room.rng, room.type
    if any(k in t for k in WET):
        room.add_block("bathtub", 1.65, 0.72, 0.56, white, bevel=0.05) if area > 3.5 else room.add_block("shower tray", 0.85, 0.85, 0.08, white)
        room.add_block("vanity", 0.7, 0.46, 0.85, white)
        s = room.add_block("toilet cistern", 0.38, 0.2, 0.85, white, bevel=0.03)
        if s:
            n = np.array([math.sin(s[1]), -math.cos(s[1])])
            block("toilet bowl", (0.36, 0.5, 0.42), (*(s[0] + n * 0.35), 0), s[1], white, 0.08)
        if r.random() < 0.5:
            room.add_block("washing machine", 0.6, 0.6, 0.85, white)
        return
    kitchen, living = "KITCHEN" in t, "LIVING" in t or "DINING" in t
    if kitchen:
        for _ in range(2 if area > 9 else 1):
            L = r.choice([1.8, 2.4, 3.0])
            s = room.add_block("counter", L, 0.62, 0.88, white if r.random() < 0.6 else wood, longest=True)
            if s:
                n = np.array([math.sin(s[1]), -math.cos(s[1])])
                block("worktop", (L + 0.01, 0.65, 0.04), (*(s[0] + n * 0.01), 0.88), s[1], dark)
                if not any(s[2].distance(w) < 0.3 for w in room.windows):
                    block("wall cupboard", (L, 0.35, 0.72), (*(s[0] - n * 0.13), 1.42), s[1], white, 0.01)
        room.add_block("fridge", 0.6, 0.64, 1.86, steel, tall=True)
    if living or (kitchen and area > 14):
        room.add_model(SOFA)
        room.add_model(CHAIR)
        room.add_model(LOW)
        room.add_model(TALL, tall=True)
        room.centre_group(r.choice(TABLE), r.choice(SEAT))
        if area > 28:
            room.add_model(SOFA)
            room.add_model(TALL, tall=True)
            room.centre_group(r.choice(["CoffeeTable_01", "modern_coffee_table_01"]), "Ottoman_01")
    elif "BED" in t or t in ("ROOM", "STUDIO"):
        room.add_model(BED)
        room.add_block("wardrobe", r.choice([1.2, 1.6, 2.0]), 0.6, r.choice([2.0, 2.2, min(2.35, room.H - 0.1)]), r.choice([white, wood]), tall=True)
        room.add_model(["metal_office_desk", *LOW])
        room.add_model(SEAT)
    elif "CORRIDOR" in t or "ENTRANCE" in t or "STORE" in t:
        if area > 4:
            room.add_model(["drawer_cabinet", "ClassicConsole_01"], tall=True)
    for _ in range(int(min(area / 7, 4))):
        room.add_model(SMALL)
    for _ in range(int(min(area / 7, 4))):  # pictures
        n = r.choice(["hanging_picture_frame_01", "hanging_picture_frame_02", "fancy_picture_frame_01"])
        _, s = model(n)
        a, b = r.choice(room.edges)
        L = np.linalg.norm(b - a)
        if L < s[0] + 0.3:
            continue
        u = (b - a) / L
        nn = np.array([-u[1], u[0]])
        c = a + u * r.uniform(s[0] / 2 + 0.1, L - s[0] / 2 - 0.1) + nn * (s[1] / 2 + 0.005)
        if all(Point(c).distance(k) > s[0] / 2 + 0.1 for k in room.windows) and all(Point(c).distance(k) > 0 for k in room.keep):
            put_model(n, (*c, 1.35), math.atan2(-nn[1], -nn[0]) - math.pi / 2)


# ------------------------------------------------------------ cameras

def rays(poly_lines, p, yaws, far=30.0):
    """Distance to the first wall for each yaw (2-D, exact)."""
    A, B = poly_lines
    d = np.stack([np.cos(yaws), np.sin(yaws)], 1)
    e = B - A
    den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
    w = A[None] - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / den
        s = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / den
    t = np.where((t > 1e-6) & (s >= -1e-6) & (s <= 1 + 1e-6), t, far)
    k = t.argmin(1)
    return t[np.arange(len(yaws)), k], k


def plan_cameras(room, n, rng):
    """Guided capture: every stretch of wall should be seen by at least two photos from different places (greedy).
    Visibility is tested in the furnished 3-D scene, so nobody photographs the back of a wardrobe."""
    scene, dg = bpy.context.scene, bpy.context.evaluated_depsgraph_get()

    def see(p, q):
        """Free line of sight between two 3-D points (stops 6 cm before q)."""
        d = q - p
        L = np.linalg.norm(d)
        hit, *_ = scene.ray_cast(dg, Vector(p), Vector(d / L), distance=max(L - 0.06, 0.01))
        return not hit

    c = np.array(room.poly.exterior.coords)[:, :2]
    seg = (c[:-1], c[1:])
    blocked = unary_union([Polygon(i["polygon"]).buffer(0.15) for i in room.items]) if room.items else Point(1e9, 1e9)
    inner = room.poly.buffer(-0.28)
    x0, y0, x1, y1 = room.poly.bounds
    cand = []
    for _ in range(6000):
        p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        if inner.contains(Point(p)) and not blocked.contains(Point(p)) and room.poly.exterior.distance(Point(p)) < 0.9:
            if all(np.linalg.norm(p - q) > 0.2 for q in cand) and scene.ray_cast(dg, Vector((*p, 1.75)), Vector((0, 0, -1)), distance=1.2)[0] is False:
                cand.append(p)
        if len(cand) >= 70:
            break
    while len(cand) < 6:  # tiny rooms
        p = np.array(room.poly.representative_point().coords[0]) + [rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15)]
        cand.append(p)
    pts, step = [], 0.15
    for a, b in zip(*seg):
        k = max(int(np.linalg.norm(b - a) / step), 1)
        nn = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
        nn = nn if room.poly.exterior.is_ccw else -nn
        pts.append(a + (b - a) * ((np.arange(k) + 0.5) / k)[:, None] + nn * 0.02)
    pts = np.concatenate(pts)
    views = []
    for i, p in enumerate(cand):
        d = pts - p
        dist = np.linalg.norm(d, axis=1)
        ang = np.arctan2(d[:, 1], d[:, 0])
        vis = rays(seg, p, ang)[0] > dist - 0.05
        p3 = np.array([*p, 1.52])
        for j in np.flatnonzero(vis):  # wall visible at chest height or above the furniture
            vis[j] = see(p3, np.array([*pts[j], 2.15])) or see(p3, np.array([*pts[j], 1.2]))
        for y in np.arange(0, 2 * math.pi, math.pi / 9):
            y = y + rng.uniform(-0.1, 0.1)
            rel = np.abs((ang - y + np.pi) % (2 * np.pi) - np.pi)
            ok = vis & (rel < HFOV / 2 * 0.95) & (dist > 0.6)
            views.append((i, p, y, np.where(ok, np.clip(dist / 2.5, 0.2, 1.0), 0)))  # step back: more floor, ceiling and corners in view
    got, out, used = np.zeros(len(pts)), [], {}
    for _ in range(n):
        gain = [np.minimum(got + q, 2.2).sum() - got.sum() - 6 * used.get(i, 0) for i, _, _, q in views]
        i, p, y, q = views[int(np.argmax(gain))]
        got = np.minimum(got + q, 2.2)
        used[i] = used.get(i, 0) + 1
        out.append((p, y))
    # walk order: neighbours in angle around the room centre, like a person going round
    m = np.mean([p for p, _ in out], 0)
    out.sort(key=lambda v: math.atan2(*(v[0] - m)[::-1]))
    return out, float((got > 0).mean())


def cam_matrix(p, z, yaw, pitch, roll=0.0):
    """OpenCV camera (x right, y down, z forward) to world."""
    f = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
    r = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    d = np.cross(f, r)
    R = np.stack([r, d, f], 1)
    c, s = math.cos(roll), math.sin(roll)
    R = R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, [*p, z]
    return M


def drift(poses, rng):
    """Simulated phone AR tracking error: 0.5 % scale, a random walk of 1 % of the way walked, 0.05 deg / m heading, plus
    5 mm / 0.2 deg jitter per photo. Assumed values, not measured on a phone."""
    out, off, yaw, s = [], np.zeros(3), 0.0, 1 + rng.gauss(0, 0.005)
    prev = poses[0][:3, 3]
    for M in poses:
        step = np.linalg.norm(M[:3, 3] - prev)
        prev = M[:3, 3]
        off = off + np.array([rng.gauss(0, 1) for _ in range(3)]) * 0.01 * step / math.sqrt(3) * 1.7
        yaw += math.radians(rng.gauss(0, 0.05)) * step
        N = M.copy()
        c, sn = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
        j = np.radians([rng.gauss(0, 0.2) for _ in range(3)])
        J = np.array([[1, -j[2], j[1]], [j[2], 1, -j[0]], [-j[1], j[0], 1]])
        U, _, Vt = np.linalg.svd(Rz @ J @ M[:3, :3])
        N[:3, :3] = U @ Vt
        N[:3, 3] = s * (Rz @ (M[:3, 3] - poses[0][:3, 3])) + poses[0][:3, 3] + off + np.array([rng.gauss(0, 0.003) for _ in range(3)])
        out.append(N)
    return out


# ------------------------------------------------------------ one home

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    MODEL.clear()
    p = bpy.context.preferences.addons["cycles"].preferences
    p.compute_device_type = "METAL"
    p.refresh_devices()
    p.metalrt = "OFF"
    for d in p.devices:
        d.use = d.type == "METAL"
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "GPU"
    s.cycles.samples, s.cycles.use_denoising, s.cycles.max_bounces = 40, True, 7
    s.cycles.diffuse_bounces, s.cycles.sample_clamp_indirect = 4, 4.0
    s.render.use_motion_blur = False
    s.render.use_persistent_data = True
    s.render.resolution_x, s.render.resolution_y = W, H_PX
    s.render.image_settings.file_format, s.render.image_settings.quality = "JPEG", 93
    s.view_settings.view_transform = "AgX"
    w = bpy.data.worlds.new("w")
    s.world = w
    w.use_nodes = True
    env = w.node_tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(next((ASSETS / "hdri").glob("*.hdr"))))
    w.node_tree.links.new(env.outputs["Color"], w.node_tree.nodes["Background"].inputs["Color"])
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    return s


def build(plan, rng):
    H = plan["height"]
    solid = unary_union([Polygon(w["outer"], w["holes"]).buffer(0) for w in plan["walls"]])
    doors = [Polygon(d["polygon"]) for d in plan["doors"]]
    wins = [Polygon(w["polygon"]) for w in plan["windows"]]
    rooms = [Room(r, doors, wins, H, rng) for r in plan["rooms"]]
    floor = unary_union([solid, *[r.poly for r in rooms], *doors, *wins]).buffer(0.03).buffer(-0.03)
    opening = unary_union([o.buffer(0.004) for o in doors + wins]) if doors + wins else Point(1e9, 1e9).buffer(0.1)
    tint = rng.choice([(0.86, 0.85, 0.82), (0.8, 0.82, 0.84), (0.88, 0.84, 0.76), (0.78, 0.82, 0.77), (0.9, 0.9, 0.9)])
    wall = image_mat("wall", rng.choice(["white_plaster_02", "white_rough_plaster", "beige_wall_001", "painted_plaster_wall"]), 2.0, 0.85, tint)
    ceil = flat_mat("ceiling", (0.88, 0.88, 0.87), 0.9)
    white, trim = flat_mat("white", (0.82, 0.82, 0.8), 0.35), flat_mat("trim", (0.85, 0.84, 0.8), 0.4)
    wood, dark = image_mat("wood", "wood_table", 1.2, 0.45), flat_mat("dark", (0.08, 0.08, 0.09), 0.3)
    steel, glass = flat_mat("steel", (0.6, 0.61, 0.62), 0.3, 0.8), flat_mat("glass", (0.9, 0.95, 1.0), 0.05, glass=True)
    leaf = rng.choice([white, wood, trim])
    prism("wall", solid.difference(opening), 0, H, wall)
    prism("slab", floor, -0.12, -0.001, ceil)
    prism("ceil", floor, H, H + 0.12, ceil)
    for d, o in zip(plan["doors"], doors):
        top = min(d.get("top", 2.05), H - 0.05)
        prism("lintel", o.buffer(0.004), top, H, wall)
        prism("sillfloor", o, -0.001, 0.003, wood)
        r = np.array(o.minimum_rotated_rectangle.exterior.coords)[:4]
        e = [r[1] - r[0], r[2] - r[1]]
        k = int(np.linalg.norm(e[1]) > np.linalg.norm(e[0]))
        wd, th = np.linalg.norm(e[k]), np.linalg.norm(e[1 - k])
        u, v, c = e[k] / wd, e[1 - k] / max(th, 1e-6), r.mean(0)
        yaw = math.atan2(u[1], u[0])
        if d.get("open_passage"):
            continue
        for sgn in (-1, 1):  # frame
            block("jamb", (0.05, th + 0.03, top), (*(c + sgn * u * (wd / 2 - 0.025)), 0), yaw, trim)
        block("head", (wd, th + 0.03, 0.05), (*c, top - 0.05), yaw, trim)
        if d["type"] == "ENTRANCE_DOOR" or (rng.random() < 0.3 and wd < 1.2):
            block("leaf", (wd - 0.1, 0.04, top - 0.06), (*c, 0.01), yaw, leaf)  # closed
        elif wd < 1.3:
            side, sw = rng.choice([-1, 1]), rng.choice([-1, 1])
            hinge = c + side * u * (wd / 2 - 0.05) + sw * v * (th / 2 + 0.02)
            a = math.radians(rng.uniform(75, 95))
            du = -side * u * math.cos(a) + sw * v * math.sin(a)
            block("leaf", (wd - 0.1, 0.04, top - 0.06), (*(hinge + du * (wd - 0.1) / 2), 0.01), math.atan2(du[1], du[0]), leaf)
    for wj, o in zip(plan["windows"], wins):
        z0, z1 = wj.get("sill", 0.9), min(wj.get("top", 2.25), H - 0.05)
        prism("sill", o.buffer(0.004), 0, z0, wall)
        prism("wlintel", o.buffer(0.004), z1, H, wall)
        r = np.array(o.minimum_rotated_rectangle.exterior.coords)[:4]
        e = [r[1] - r[0], r[2] - r[1]]
        k = int(np.linalg.norm(e[1]) > np.linalg.norm(e[0]))
        wd, th = np.linalg.norm(e[k]), np.linalg.norm(e[1 - k])
        u, c = e[k] / wd, r.mean(0)
        yaw = math.atan2(u[1], u[0])
        block("pane", (wd, 0.01, z1 - z0), (*c, z0), yaw, glass)
        n = max(1, round(wd / 1.0))
        for j in range(n + 1):
            block("mullion", (0.06, 0.07, z1 - z0), (*(c + u * (-wd / 2 + 0.03 + j * (wd - 0.06) / n)), z0), yaw, trim)
        for z in (z0, z1 - 0.06):
            block("rail", (wd, 0.07, 0.06), (*c, z), yaw, trim)
    for r in rooms:
        wet = any(k in r.type for k in WET)
        tex = rng.choice(["interior_tiles", "grey_tiles", "large_floor_tiles_02", "floor_tiles_06"] if wet or r.type == "KITCHEN" else
                         ["wood_floor", "laminate_floor_02", "laminate_floor_03", "herringbone_parquet", "diagonal_parquet"])
        prism("floor", r.poly.buffer(0.01), -0.001, 0.002, image_mat("f_" + tex, tex, 2.0, 0.4))
        furnish(r, r.poly.area, white, wood, dark, steel)
        # ceiling lights: one per ~8 m2
        spots, inner = [], r.poly.buffer(-0.5)
        inner = r.poly if inner.is_empty else inner
        for _ in range(max(1, round(r.poly.area / 5.5))):
            best = None
            for _ in range(80):
                x0, y0, x1, y1 = inner.bounds
                p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
                if inner.contains(Point(p)):
                    s = min([np.linalg.norm(p - q) for q in spots] + [r.poly.exterior.distance(Point(p)) * 1.8])
                    if best is None or s > best[0]:
                        best = (s, p)
            if best:
                spots.append(best[1])
        for p in spots:
            li = bpy.data.lights.new("l", "AREA")
            li.energy, li.size, li.color = rng.uniform(30, 48), 0.45, (1, 0.94, 0.86)
            ob = bpy.data.objects.new("l", li)
            ob.location = (*p, H - 0.06)
            bpy.context.scene.collection.objects.link(ob)
            block("lamp", (0.4, 0.4, 0.04), (*p, H - 0.045), 0, white, 0.01)
    return rooms


def shots(area):
    return int(np.clip(round(6 + area * 0.32), 8, 20))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", default="data/sim/plans")
    ap.add_argument("--out", default="data/sim/homes")
    ap.add_argument("--only")
    ap.add_argument("--preview", action="store_true", help="two photos per room")
    ap.add_argument("--portrait", action="store_true", help="phone held upright: 576 x 768, 53 deg wide, 67 deg high (use another --out)")
    ap.add_argument("--tilt", type=float, help="alternate between this many degrees down and half as many up instead of 3-13 down")
    ap.add_argument("--small-upright", type=float, default=0, help="rooms below this many m2: phone upright, aimed 30 deg down and 15 deg up in turn")
    a = ap.parse_args(sys.argv[1:])
    global W, H_PX, HFOV
    if a.portrait:
        fx = W / 2 / math.tan(HFOV / 2)
        W, H_PX = H_PX, W
        HFOV = 2 * math.atan(W / 2 / fx)
    order = lambda f: ("_test_" in f.stem, f.stem[0] == "H", f.stem)  # noqa: E731
    for f in sorted(Path(a.plans).glob("*.json"), key=order):
        if a.only and f.stem not in a.only.split(","):
            continue
        out = Path(a.out) / f.stem
        if (out / "scene.json").exists():
            continue
        plan = json.loads(f.read_text())
        rng = random.Random(f.stem)
        t0 = time.time()
        s = reset()
        rooms = build(plan, rng)
        cam = bpy.data.cameras.new("cam")
        cam.sensor_fit, cam.angle, cam.clip_start = "HORIZONTAL", HFOV, 0.05
        co = bpy.data.objects.new("cam", cam)
        s.collection.objects.link(co)
        s.camera = co
        fx = W / 2 / math.tan(HFOV / 2)
        K = [[fx, 0, W / 2], [0, fx, H_PX / 2], [0, 0, 1]]
        meta, poses, frame = [], [], []
        for i, r in enumerate(rooms):
            if i not in plan.get("shoot", range(len(rooms))):
                continue
            n = shots(r.poly.area)
            if a.small_upright:
                up = r.poly.area < a.small_upright
                W, H_PX = (576, 768) if up else (768, 576)
                HFOV, a.tilt = 2 * math.atan(W / 2 / fx), 30.0 if up else None
            views, cover = plan_cameras(r, n, rng)
            views = views[:2] if a.preview else views
            for j, (p, y) in enumerate(views):
                M = cam_matrix(p, rng.uniform(1.42, 1.62), y + rng.uniform(-0.05, 0.05), math.radians(rng.uniform(-13, -3) if a.tilt is None else (-a.tilt if j % 2 else a.tilt / 2) + rng.uniform(-4, 4)), math.radians(rng.gauss(0, 1.0)))
                poses.append(M), frame.append((W, H_PX))
                meta.append((f"room{i:02d}", f"r{i:02d}_{j:02d}.jpg"))
            print(f"{f.stem} room {i} {r.type} {r.poly.area:.1f} m2 photos {len(views)} wall coverage {cover:.0%}", flush=True)
        for M, (rn, name), (w, h) in zip(poses, meta, frame):
            s.render.resolution_x, s.render.resolution_y = w, h
            cam.angle = 2 * math.atan(w / 2 / fx)
            co.matrix_world = Matrix(M.tolist()) @ Matrix.Diagonal((1, -1, -1, 1))
            s.render.filepath = str((out / rn / name).resolve())
            bpy.ops.render.render(write_still=True)
        for tag, P in (("ar_true", poses), ("ar", drift(poses, rng))):
            (out / f"{tag}.json").write_text(json.dumps({n: {"K": [[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], "cam2world": M.tolist()} for M, (_, n), (w, h) in zip(P, meta, frame)}))
        (out / "scene.json").write_text(json.dumps({"id": f.stem, "photos": len(poses), "seconds": round(time.time() - t0, 1),
                                                    "furniture": [r.items for r in rooms]}, default=float))
        print(f"== {f.stem}: {len(poses)} photos in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
