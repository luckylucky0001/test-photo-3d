**English** | [简体中文](README.zh-CN.md)

# A few photos → 3D room → does the furniture fit? (local, offline evaluation on Apple Silicon)

On a Mac with an **Apple M6 / 32 GB / macOS 27**, all 9 open-source 3D reconstruction models (from 6 projects) and SpatialLM were installed and run through standard benchmarks **fully offline**,
together with ready-to-use deployment code: photos → metric-scale point cloud → walls/doors/windows/furniture → which wall a given piece of furniture fits against.

**📖 Write-up (charts, architecture diagram, data analysis): [docs/ARTICLE.md](docs/ARTICLE.md)** · All numbers: [results/tables.md](results/tables.md)

**🚀 From benchmark to product (model choice, licenses, ARKit / ARCore, app and server integration): [docs/PRODUCTION.md](docs/PRODUCTION.md)**

**🛋️ What the customer sees after leaving the room (3D view, photo composites, 3DGS vs world models, CPU-only): [docs/VISUALIZATION.md](docs/VISUALIZATION.md)**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/architecture-dark.svg">
  <img src="docs/figures/architecture.svg" alt="Photos + AR poses → MapAnything-Apache → gravity/Manhattan alignment → SpatialLM → fit check" width="100%">
</picture>

## Key findings

> **Correction (2026-12-17)**: the first version said "MapAnything-Apache is only about 4 cm off on a 2 m measurement". That was a benchmark bug (the model was reading the ground-truth intrinsics, depth and poses that ship with the dataset); see [Section 5 of the write-up](docs/ARTICLE.md#5-running-on-a-mac-pitfalls-we-hit). The findings below are the corrected ones.

* **With photos alone, no model measures accurately in a room it has never seen**: on 8 ETH3D indoor photos, the three metric-scale models have measuring errors of 11–16% (DA3-Nested 11%, MapAnything 14%, MapAnything-Apache 16%), i.e. a 2 m measurement is 20–30 cm off.
* **Scale has to come from the phone**: `deploy/recon.py --cameras` takes the intrinsics and metric camera poses recorded by ARKit / ARCore, and scales the result to meters using the AR camera positions. With AR simulated from ground truth, on 11 real rooms with laser scans (16 photos), the median side-length error drops from 14 cm to 4 cm and the maximum from 65 cm to 25 cm, with a ceiling-height error of 2 cm. Giving only the EXIF focal length does not improve size measurement. DA3-Large scaled to the AR camera positions measures better on 8 ETH3D photos (4.0% vs MapAnything-Apache's 6.8%) but worse on the only unseen whole room, and **its license is disputed** (Hugging Face card: Apache-2.0; official GitHub README: CC BY-NC 4.0), so treat it as non-commercial until confirmed ([docs/PRODUCTION.md](docs/PRODUCTION.md)).
* **Always use the 1× main camera**: DA3's poses collapse on the 124° ultra-wide, while MapAnything-Apache, the other way round, misestimates the focal length at a narrow field of view; keep to one camera and let `recon.py --cameras` pad the photos to the view the model knows (passing the intrinsics alone is not enough).
* **The whole pipeline runs offline on a Mac**: 8 photos take about 7 s on the Mac GPU (bf16) and about 23 s on CPU only. Only 3DGS rendering needs an NVIDIA GPU, and the fit verdict does not use it.
* **Don't trust SpatialLM alone for "does it fit"**: furniture it fails to detect is treated as empty floor, so "says it fits when it actually does not" happens 31% of the time. Adding the point cloud as a second opinion, and answering only when the two agree, gives a direct answer in 76% of cases, with 90% accuracy.
* **SpatialLM is CC-BY-NC**: room dimensions and obstacles can both be taken straight from the point cloud; doors and windows now come from the photos instead ([docs/FLOORPLAN.md](docs/FLOORPLAN.md)).

## Floor plan of a whole home

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/floorplan-homes-dark.svg">
  <img src="docs/figures/floorplan-homes.svg" alt="Floor plans computed from photos for homes the method had never seen, with the true outlines" width="100%">
</picture>

**Photos → floor plan with walls, doors, windows and areas, without SpatialLM, using only models and libraries that may be used commercially** (this repo's own code has no license file yet). On 13 homes the method had never seen (2B1B to 4B3B, 104 rooms), computed and true rooms overlap by **87%** and the total floor area is off by **2.4%** on average. Doors and windows are less reliable (offline, half of the windows are missed), so the app should let the user correct them. When photos are processed while shooting, the user waits **about 3 s** after the last photo (four other homes, one run each, on one Apple M6 Mac, offline; upload time not included).

The layouts are real apartments, but the photos are rendered and the phone's tracking drift is simulated: a test with real phones in real homes is still to be done.

```bash
scripts/setup_floorplan.sh
```

```bash
envs/mapa/bin/python deploy/photos_to_plan.py --home examples/home_3b2b --out outputs/example
```

How it works, results, speed, capture guide and limits: **[docs/FLOORPLAN.md](docs/FLOORPLAN.md)**.

## What the customer sees

The same measured placement, shown two ways: an interactive 3D view that runs in any browser (`viewer/`), and the sofa rendered into one of the customer's own photos. No generative model decides where the sofa goes or how big it is. Details and the comparison with 3DGS and world models: [docs/VISUALIZATION.md](docs/VISUALIZATION.md).

![Cut-away 3D view of the scanned office with a 1.60 m sample sofa against the left wall, its dimensions and the free floor in front](docs/visuals/3d-dollhouse-en.jpg)

![Left: one of the room's photos with the old white sofa. Right: the same photo with the new sofa rendered in its place](docs/visuals/photo-before-after.jpg)

## Models and their status on the Mac

| Model | Role | Weight license | On the Mac |
|---|---|---|---|
| MapAnything / **MapAnything-Apache** (Meta) | Multiple images → cameras + dense point cloud, **metric scale** | CC-BY-NC / **Apache-2.0** | ✅ Native PyTorch, MPS; fixed one MPS hang |
| Depth Anything 3 (ByteDance Seed): Giant-1.1 / Nested-Giant-Large-1.1 / **Large-1.1** | Any-view geometry; Nested has metric scale | CC-BY-NC / CC-BY-NC / ⚠️ **disputed** (card: Apache-2.0, GitHub README: CC BY-NC 4.0) | ✅ Removed xformers, made the colmap export lazy-loaded |
| VGGT-1B (Meta) | Multiple images → cameras + depth | CC-BY-NC (commercial version requires an application on HF) | ✅ |
| **Pi3** (reference) | Multi-image geometry | **BSD-2** | ✅ |
| HunyuanWorld-Mirror (Tencent) | Multiple images → geometry + 3DGS | Tencent Hunyuan Community License | ⚠️ Geometry ✅; 3DGS rendering needs CUDA |
| **AnySplat** | Multiple images → 3DGS | **MIT** | ⚠️ Cameras/depth ✅; 3DGS rendering needs CUDA |
| SpatialLM1.1-Qwen-0.5B (Manycore) | Point cloud → wall/door/window/furniture boxes | CC-BY-NC | ✅ Rewrote `spconv.SubMConv3d` in pure PyTorch, disabled flash-attn |

> For personal research and self-testing, the CC-BY-NC weights are fine. For a commercial product for a client: use only the weights whose license is in **bold**, and re-check the terms in the official repositories yourself.

## Benchmark data (individuals can download it directly, no institutional application needed)

| Benchmark | Contents | Used in this repo |
|---|---|---|
| MapAnything dense multi-view benchmark (HF `facebook/map-anything-benchmarking`) | ETH3D + ScanNet++ v2, laser-scan ground truth; pose / pointmap / depth / metric scale | All 13 ETH3D scenes (7 indoor + 6 outdoor) + the 10 smallest rooms of the ScanNet++ test set |
| SpatialLM-Testset (HF `manycore-research/SpatialLM-Testset`) | 107 indoor point clouds + human-annotated layouts | All of it, official `eval.py` |
| Room size (new in this repo) | ScanNet++ laser meshes with semantics, ETH3D office laser-depth fusion | Length, width and ceiling height of 11 real rooms |

On top of the official metrics, this repo adds a **direct measuring error**: with no alignment of any kind, it compares "the distance between two points as measured by the model" with the true distance, in other words "how far off a 2 m wall would be if you measured it with this model".

## Repository layout

```
docs/ARTICLE.md               The write-up
docs/FLOORPLAN.md             Photos → floor plan of a whole home without SpatialLM: method, results, speed, capture guide
docs/PRODUCTION.md            From benchmark to product: model choice, licenses, phone AR, app/server integration, serve.py gaps
docs/VISUALIZATION.md         Showing the result to the customer: 3D view, photo composites, 3DGS, world models, CPU-only
docs/visuals/                 Screenshots and composites used by VISUALIZATION.md
docs/figures/                 Figures for the write-up (SVG, one light and one dark version each, following the GitHub theme)
deploy/recon.py               Photo folder (+ optional AR cameras) → points.ply + cameras.json + meta.json (--device mps|cpu|cuda)
deploy/layout.py              Point cloud → gravity/Manhattan alignment → SpatialLM → room dimensions + furniture fit check
deploy/fitcheck.py            Fit check: looks for a continuous free stretch along each wall on a 2D floor plan; answers only when furniture boxes and point cloud agree
deploy/photos_to_plan.py      Photos of a home, room by room → plan.json + plan.svg (one command, or a library for live capture)
deploy/fuse.py                Puts the depth on the phone's true camera rays and makes overlapping photos agree
deploy/openings.py            Doors, windows and tall furniture: boxes in photos → positions on the walls (Claude or offline)
deploy/detector.py            The offline recognizer (Grounding DINO)
deploy/floorplan.py           Point cloud → room outline with walls in any direction (geometry only)
deploy/roomplan.py            One room: fuse + openings + outline
deploy/homeplan.py            Rooms → home: drift correction, doors joined between rooms, wall bodies
deploy/plan_svg.py            Drawing of the plan
deploy/serve.py               Optional: local HTTP API (binds to 127.0.0.1 only, runs in the foreground, Ctrl-C to quit)
bench/dense_n_view_mps.py     MPS port of the official dense multi-view benchmark (same data, same sampling, same metrics) + new metrics and timing
bench/adapters/               Connects WorldMirror and AnySplat to the same evaluation interface
bench/shims/                  Pure-PyTorch stand-ins for spconv / torch_scatter / xformers
bench/spatiallm_mps.py        SpatialLM inference on the Mac (--greedy for optional greedy decoding)
scripts/setup.sh              One-command environment setup (pins upstream commits, applies patches, installs dependencies with uv)
scripts/download_*.py         Download weights / benchmark data
scripts/run_*.sh              The individual benchmarks (all offline)
scripts/eval_fit.py           Agreement of "does it fit" with the human-annotated layouts (random sampling / greedy / 5-run vote)
scripts/eval_fit_occupancy.py Obstacles from furniture boxes, from the point cloud, or answer only when both agree
scripts/field_test.py         Check real rooms with a tape measure (template: docs/field_test_template.csv)
scripts/eval_room_size.py     Room length/width and ceiling height vs laser scan
scripts/eval_room_views.py    Overall scale with 8 / 16 / 32 photos
scripts/make_ar_cameras.py    Builds the AR camera file for recon.py --cameras from benchmark ground truth (simulated phone AR)
scripts/eval_fit_scale.py     Whether fit verdicts flip when there is only scale error (simulation)
scripts/make_*.py             The write-up's figures, architecture diagram and full data tables
viewer/                       Interactive 3D view (index.html), photo compositing page, sample sofa model, local helper server
examples/home_3b2b/           A 3B2B home with rendered photos, to try photos_to_plan.py
scripts/setup_floorplan.sh    Smallest install for the floor plan (one environment, two models)
scripts/sim_*.py              Test homes: picks real layouts (Swiss Dwellings), renders photos in Blender, lists the jobs
scripts/eval_rooms.py         Floor-plan accuracy per room; eval_homeplan.py: whole homes; eval_laser_phone.py: real photos
scripts/detect_local.py       Runs the offline recognizers over the test homes
scripts/make_visuals.py       Scene data for viewer/ (point cloud, layout, fit verdict, placement) and cameras for compositing
scripts/finish_composites.py  Blur and grain inside the sofa's mask for the photo composites
patches/                      Three minimal changes to upstream repositories
requirements/                 Locked dependencies for the two Python environments
results/                      All benchmark results (per-set jsonl, summary json, tables)
```

## Reproduce

```bash
scripts/setup.sh                                      # creates .tools/uv, envs/mapa (py3.12), envs/spatiallm (py3.11)
.tools/bin/python scripts/download_weights.py         # ~42 GB → ~/.cache/huggingface
.tools/bin/python scripts/download_benchmark_data.py  # ~88 GB → data/
scripts/run_benchmark.sh "8 4"                        # main benchmark, offline (HF_HUB_OFFLINE + proxies pointed at a closed port)
scripts/run_followups.sh                              # SpatialLM → fit agreement → examples → room size → speed/precision → end-to-end example
scripts/run_room_views.sh                             # overall scale with 8 / 16 / 32 photos
scripts/run_fov_crop.sh                               # field-of-view control: ScanNet++ photos cropped to 85°
scripts/run_mapa_rerun.sh                             # MapAnything re-run with photos only (corrected) + intrinsics / field-of-view / speed comparisons
scripts/run_mapa_posed.sh                             # MapAnything-Apache + ground-truth intrinsics and metric poses (simulated phone AR)
scripts/run_mapa_16v.sh                               # MapAnything-Apache with 16 photos (ETH3D)
scripts/run_room_ar.sh                                # room size for 11 rooms + AR poses
scripts/run_camscale.sh                               # measuring error after scaling to the AR camera positions (several models)
scripts/run_device_compare.sh                         # Mac GPU vs CPU only
envs/spatiallm/bin/python scripts/eval_fit_scale.py   # effect of scale error on fit verdicts (simulation, CPU only)
envs/mapa/bin/python scripts/make_figures.py          # data figures for the write-up
envs/mapa/bin/python scripts/make_diagrams.py         # architecture diagram, evaluation flow diagram
envs/spatiallm/bin/python scripts/make_showcase_figures.py
envs/mapa/bin/python scripts/make_report.py           # results/tables.md
```

With 32 GB of unified memory, **do not run two GPU jobs at the same time**; in practice this fills up swap.

## Deployment usage

```bash
# 1. Photos + AR cameras → metric point cloud (Apache-2.0 weights, commercial use allowed)
envs/mapa/bin/python deploy/recon.py --images ~/Desktop/room_photos --cameras ar_cameras.json --out out/room
#    ar_cameras.json: intrinsics K and metric camera pose for each photo (recorded by ARKit / ARCore); format at the top of deploy/recon.py
#    Also runs without --cameras, but with photos only the scale is 10–20% off in rooms the model has not seen (write-up 4.1)
#    On the Mac GPU the default is bf16 (--precision auto): same accuracy, 2.7× faster; add --precision fp32 to compare digit for digit with the benchmark numbers

# 2. Point cloud → room structure + which wall a 2.0 × 0.9 × 0.85 m sofa fits against
envs/spatiallm/bin/python deploy/layout.py --points out/room/points.ply --cameras out/room/cameras.json \
    --out out/room/layout --fit 2.0x0.9x0.85
#    fit_verdict in summary.json: fits / does_not_fit / please_check (when furniture boxes and point cloud disagree)
#    Greedy decoding by default, so the same set of photos always gets the same answer; --decode sample is the official random sampling
#    Optional --safety-band 0.05: also answer please_check when free space and furniture length differ by less than 5% of the wall length (absorbs scale error, off by default)

# Machines without a GPU: add --device cpu to both steps (MapAnything turns on low-memory mode by default)
envs/mapa/bin/python deploy/recon.py --images ~/Desktop/room_photos --out out/room --device cpu --threads 12

# Optional: local API (runs in the foreground, does not start at boot)
envs/mapa/bin/python deploy/serve.py --model mapanything_apache --port 8765
curl -F images=@1.jpg -F images=@2.jpg -F images=@3.jpg http://127.0.0.1:8765/reconstruct -o room.zip
```

## Nothing starts at boot

This repo has no launchd plist, login item, cron job or `brew services`; every script runs in the foreground and exits when it is done.
To clean up, delete this directory, and also:

* `~/.cache/huggingface/hub/models--*` (model weights)
* `~/.cache/torch/hub` (DINOv2 initialization weights)
* `~/.local/share/uv/python`, `~/.cache/uv` (Python builds and package cache downloaded by uv)

## Data and licenses

ETH3D is CC BY-NC-SA 4.0; SpatialLM-Testset is CC BY-NC 4.0; ScanNet++ is used only to compute metrics, and this repo does not distribute any of its images or geometry.
This repo does not ship a license file yet; code adapted from upstream (e.g. `bench/dense_n_view_mps.py`, derived from MapAnything, Apache-2.0) is under its respective upstream license.
