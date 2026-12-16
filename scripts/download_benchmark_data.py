"""Download + extract the MapAnything dense N-view benchmark data (WAI format).

Source: https://huggingface.co/datasets/facebook/map-anything-benchmarking (Apache-2.0, not gated)
Note: the ScanNet++ part is derived from ScanNet++ (see its own terms of use: non-commercial research).

We download the full ETH3D test split (13 scenes, ~10 GB) and a subset of ScanNet++ v2 test scenes
(the 10 smallest, ~84 GB) so the whole benchmark fits a laptop. TartanAirV2-WB is skipped (synthetic,
not room-like). Zips are deleted after extraction.

Usage:
    python scripts/download_benchmark_data.py --out data/mapa_bench [--snpp-scenes N]
"""

import argparse
import os
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "facebook/map-anything-benchmarking"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mapa_bench")
    ap.add_argument("--zips", default="data/mapa_bench_zips")
    ap.add_argument("--snpp-scenes", type=int, default=10, help="number of (smallest) ScanNet++ scenes")
    ap.add_argument("--keep-zips", action="store_true")
    args = ap.parse_args()

    info = HfApi().repo_info(REPO, repo_type="dataset", files_metadata=True)
    files = {s.rfilename: s.size for s in info.siblings if s.rfilename.endswith(".zip")}
    eth3d = sorted(f for f in files if f.startswith("eth3d/"))
    snpp = sorted((f for f in files if f.startswith("scannetppv2/")), key=lambda f: files[f])[: args.snpp_scenes]
    todo = eth3d + snpp
    print(f"{len(todo)} zips, {sum(files[f] for f in todo) / 1e9:.1f} GB")

    out = Path(args.out)
    for f in todo:
        scene_dir = out / Path(f).parent / Path(f).stem
        if (scene_dir / "scene_meta.json").exists():
            print("skip (extracted)", f)
            continue
        p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=args.zips)
        print("extract", f, flush=True)
        with zipfile.ZipFile(p) as z:
            names = z.namelist()
            # zips contain <scene>/... at top level
            z.extractall(out / Path(f).parent)
        if not (scene_dir / "scene_meta.json").exists():
            print("WARNING: unexpected layout in", f, names[:5])
        if not args.keep_zips:
            os.remove(p)
    print("done")


if __name__ == "__main__":
    main()
