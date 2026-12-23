"""Download the CC0 furniture, textures and one HDRI used by scripts/sim_render.py from Poly Haven (about 100 MB).

    python3 scripts/sim_assets.py          # -> data/sim_assets, skips what is already there
"""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "sim_assets"
MODELS = """Sofa_01 sofa_02 sofa_03 GothicBed_01 vintage_day_bed ArmChair_01 modern_arm_chair_01 mid_century_lounge_chair
CoffeeTable_01 modern_coffee_table_01 modern_coffee_table_02 WoodenTable_01 WoodenTable_02 round_wooden_table_01 WoodenChair_01
dining_chair_02 painted_wooden_chair_01 SchoolChair_01 modern_wooden_cabinet painted_wooden_cabinet painted_wooden_cabinet_02
GothicCabinet_01 vintage_cabinet_01 wooden_bookshelf_worn Shelf_01 steel_frame_shelves_01 wooden_display_shelves_01
ClassicNightstand_01 GothicCommode_01 metal_office_desk Television_01 electric_stove ClassicConsole_01 side_table_01 Ottoman_01
fancy_picture_frame_01 fancy_picture_frame_02 hanging_picture_frame_01 hanging_picture_frame_02 potted_plant_01 potted_plant_02
potted_plant_04 drawer_cabinet dining_table""".split()
TEXTURES = """wood_floor laminate_floor_02 laminate_floor_03 herringbone_parquet diagonal_parquet wood_floor_deck interior_tiles
large_floor_tiles_02 grey_tiles long_white_tiles square_tiles floor_tiles_06 marble_tiles white_plaster_02 white_rough_plaster
beige_wall_001 painted_plaster_wall grey_plaster yellow_plaster wood_table wood_table_001 fabric_pattern_05 fabric_pattern_07
denim_fabric quatrefoil_jacquard_fabric""".split()
HDRI = ["potsdamer_platz"]
UA = {"User-Agent": "recon-bench-asset-fetch/1.0"}


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()


def save(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        b = get(url)
        path.write_bytes(b)


def model(n):
    d = ROOT / "models" / n
    if (d / "done").exists():
        return n, "ok"
    try:
        g = json.loads(get(f"https://api.polyhaven.com/files/{n}"))["gltf"]["1k"]["gltf"]
        save(g["url"], d / f"{n}.gltf")
        for rel, f in g["include"].items():
            save(f["url"], d / rel)
        (d / "done").touch()
        return n, "ok"
    except Exception as e:  # noqa: BLE001
        return n, repr(e)[:80]


def texture(n):
    d = ROOT / "textures" / n
    try:
        f = json.loads(get(f"https://api.polyhaven.com/files/{n}"))
        save(f["Diffuse"]["1k"]["jpg"]["url"], d / "diffuse.jpg")
        if "nor_gl" in f:
            save(f["nor_gl"]["1k"]["jpg"]["url"], d / "normal.jpg")
        return n, "ok"
    except Exception as e:  # noqa: BLE001
        return n, repr(e)[:80]


def hdri(n):
    f = json.loads(get(f"https://api.polyhaven.com/files/{n}"))
    save(f["hdri"]["1k"]["hdr"]["url"], ROOT / "hdri" / f"{n}.hdr")
    return n, "ok"


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(model, MODELS)) + list(ex.map(texture, TEXTURES)) + list(ex.map(hdri, HDRI))
    print("failed:", [r for r in res if r[1] != "ok"])
    print("MB:", round(sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) / 1e6, 1))
