**English** | [简体中文](VISUALIZATION.zh-CN.md)

# Showing the furniture in the customer's room after they have left

The customer took photos and left the room. Now they want to see what the new sofa would look like there, and whether it fits.
This page compares the ways to show that, explains where 3DGS and world models fit in, and shows a working demo built from this repo's pipeline.

**One rule decides most of the design:** the furniture's size and position must come from measurement. A generative model may polish the picture, but must never decide where the furniture is or how big it is. The customer will decide whether to buy from this picture; a sofa drawn 10 cm too short, or floor space that isn't really there, turns into a return.

## The demo

The room is the ETH3D "office" scene: 16 photos → MapAnything-Apache scaled to (simulated) phone AR poses → SpatialLM layout → fit check.
The product is a sample two-seat sofa, **1.60 × 0.94 × 0.82 m**, built from simple shapes at its true size.
It is placed where the office's white sofa stands, against the left wall.

### 1. Interactive 3D view (runs in any browser)

| Dollhouse | Floor plan | Eye level |
|---|---|---|
| ![Cut-away dollhouse view: the scanned office as a colored point cloud, walls cut at 2.3 m, the green sofa against the left wall with its dimensions](visuals/3d-dollhouse-en.jpg) | ![Top-down floor plan with the sofa footprint in yellow and the free floor in front](visuals/3d-plan-en.jpg) | ![Eye-level view of the green sofa in the corner](visuals/3d-eye-en.jpg) |

* Walls and floor come from the SpatialLM layout; everything else is the reconstructed point cloud in its own colors.
  Walls facing the camera are hidden, so you can always see in.
* The sofa sits on a yellow outline of its footprint, with its length, depth and height, the gap to the nearest object (0.34 m) and the free floor in front (1.92 m).
* "Room now" shows the room as captured, with the old sofa; "With new sofa" replaces it.
  There are three colorways, and English / 中文 labels.

<details><summary>The room as captured ("Room now")</summary>

![The same dollhouse view without the new sofa: the old white sofa is visible against the left wall](visuals/3d-dollhouse-now.jpg)
</details>

To open it locally (it loads three.js from a CDN, so it needs internet):

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory viewer
```

Then open <http://127.0.0.1:8000/>. Stop the server with Ctrl-C; nothing keeps running.

### 2. The sofa rendered into the room's own photo

![Left: one of the 16 photos, with the old white sofa against the wall. Right: the same photo with the new green sofa in its place](visuals/photo-before-after.jpg)

*Left: the photo as taken. Right: the new sofa, rendered with that photo's camera.*

![The same composite in three colorways: forest-green velvet, caramel leather, oat bouclé](visuals/photo-colourways.jpg)

*Forest-green velvet, caramel leather, oat bouclé.*

How it is made, with no generative model involved:

1. **Camera.** The photo's intrinsics and pose come from the reconstruction, so the sofa is drawn exactly where the measured room says it stands.
2. **Occlusion.** The reconstructed point cloud is drawn first into the depth buffer only.
   Anything the reconstruction places in front of the sofa hides it. The old sofa's points are removed, since the new one replaces it.
3. **Light.** Exposure and light color are calibrated by rendering a white sofa in the old sofa's place and matching its brightness to the photo.
   A soft key light casts shadows on the floor and wall.
4. **Finish.** A light blur and film grain inside the sofa's mask, so it matches the photo's sharpness and noise.

### 3. The fit verdict behind both pictures

| | |
|---|---|
| Verdict at this wall | **Fits** (both opinions agree) |
| Needed | 1.70 m = 1.60 m + 5 cm clearance at each end |
| Free along the wall | 1.70 m by the furniture boxes · 2.03 m by the point cloud |
| Nearest object on the floor | 0.34 m (the desk) |
| Free floor in front | 1.92 m |

It is a close call: by the furniture boxes only 3 mm are left beyond the clearance. A real product page should say "fits, but measure the gap by the desk", which is what the demo says.

## Ways to show furniture in a room

| Approach | Size and position | Looks like their room | Change the viewpoint | Needs an NVIDIA GPU | Effort | In this repo |
|---|---|---|---|---|---|---|
| **3D view**: room as point cloud or simple walls, product model at true size | Exact (measured) | Recognisable, not photoreal | Any angle | No; renders in the viewer's browser | Low | ✅ `viewer/` |
| **Render into the customer's photos** | Exact (photo's own camera) | Most: the background *is* their photo | Only the angles they photographed | No; browser WebGL | Low–medium | ✅ `viewer/composite.html` |
| Phone AR, live | Exact | Most (live camera) | Walk around | No (on the phone) | Low, but only while they are in the room | — |
| Textured mesh (point cloud → mesh → photo textures) | Exact | Medium: walls and floors good, small objects and reflections smeared | Any angle | No; CPU is enough | Medium | — |
| 3DGS, trained on a Mac (OpenSplat Metal build, Brush on WebGPU) | Furniture exact; room geometry approximate | High, from any angle | Any angle | The projects say no; **not tested here** | Medium–high | — |
| 3DGS, trained on a cloud GPU, viewed on the device | Furniture exact; room geometry approximate | High | Any angle | Training yes, viewing no | High | — |
| World model / generative scene | **Not trustworthy**: invents geometry and scale | Very realistic, but not necessarily their room | Generated | Yes, large GPUs | High | — |

**Recommendation for "the customer has left the room":**

1. Show the **3D view** first. It is the only one that answers "does it fit, and how much space is left?" from any angle.
2. Next to it, show **the product rendered into one or two of their own photos**. That is the most convincing picture and costs almost nothing extra: the camera and depth are already there.
3. Add **3DGS** only if free walk-through with photoreal quality becomes a product requirement.
4. Use **world models** only for a labelled "inspiration mode" (for example "show this room in a Scandinavian style"), kept separate from the fit verdict.

## What 3DGS is, and why it needs CUDA

3D Gaussian Splatting represents a room as hundreds of thousands to millions of small, semi-transparent colored ellipsoids.
Each has a position, shape, orientation, opacity, and a color that changes with the viewing angle, so it can show reflections and highlights.
They are sorted by depth and blended onto the screen, which is fast, and from new angles the result looks like a photo. That is what "photoreal rendering" (novel-view synthesis) means here.

| Step | What happens | What it needs |
|---|---|---|
| Training | Fit every ellipsoid's parameters to the photos: thousands to tens of thousands of iterations per room | The reference 3DGS code and gsplat use hand-written CUDA kernels, so an NVIDIA GPU; minutes to half an hour |
| Viewing | Draw the trained ellipsoids | Light: browsers and phones can do it, no CUDA |

* AnySplat and WorldMirror skip per-room training and predict the ellipsoids directly.
  On the Mac their networks ran, but turning ellipsoids into an image calls gsplat, which only has a CUDA build. That is why this repo evaluates only their cameras and depth.
* 3DGS geometry is not meant for measuring: the ellipsoids sit roughly around surfaces, with no crisp wall.
  Measure on the point cloud; use 3DGS only for looks.
* Putting new furniture into a 3DGS scene has a lighting problem of its own: the room's light is baked into the ellipsoid colors, while the furniture is lit separately.
  Without extra work on occlusion and shadows, the two often don't look like they belong together.

## World models

Two kinds are relevant (neither was tested here; this is from public material):

* **Real-time video world models** (for example Genie 3) generate frames as you move. There is no geometry behind the frames to measure.
* **Image-to-3D-scene generators** (for example World Labs' Marble, Tencent HunyuanWorld) output 3DGS or meshes.
  Their scale and any part of the room that wasn't photographed are the model's guess.

Their strength, filling in what wasn't seen with something plausible, is the opposite of "show me *my* room as it is".
Generating an explorable world also costs far more GPU time than this whole pipeline.

## Can it run on a CPU-only machine?

Yes, with the numbers measured on this Mac (details in [the write-up, section 4.5](ARTICLE.md#45-mac-gpu-or-cpu-only)):

| Step | Where it runs | CPU only? |
|---|---|---|
| Photos → point cloud → layout → fit verdict | Server | **Yes**: about 23 s for 8 photos on the M6 CPU in low-memory mode, peak 10.4 GB (about 7 s on the Mac GPU). Intel / AMD servers not tested |
| 3D view | Customer's browser (WebGL) | The server only sends a 4 MB file; it needs no GPU |
| Render into the customer's photo | A browser (WebGL) | Render it in the customer's browser, or in headless Chrome on the server. Headless Chrome without a GPU falls back to software WebGL (SwiftShader), which should work but is slow and **was not tested** |
| 3DGS training | Server | No: needs CUDA (or the untested Mac / WebGPU ports) |

## Reproduce

```bash
# 1. Scene data for the viewer (and, under the scratch folder, the photos, cameras and dense point cloud for compositing)
envs/spatiallm/bin/python -W ignore scripts/make_visuals.py --scratch /tmp/recon-bench-visuals

# 2. Composites: a local helper serves the scratch folder plus viewer/, and saves what the page renders
python3 viewer/serve_local.py 8765 /tmp/recon-bench-visuals
#    open  http://127.0.0.1:8765/viewer/composite.html?photo=DSC_0243&color=green&out=f_green.png
#    and   http://127.0.0.1:8765/viewer/composite.html?photo=DSC_0243&pass=mask&out=f_mask.png
#    (repeat with color=caramel / oat), then stop the helper with Ctrl-C

# 3. Blur and grain inside the sofa's mask → viewer/img/
envs/mapa/bin/python scripts/finish_composites.py /tmp/recon-bench-visuals/out
```

`make_visuals.py` also re-runs the fit check and writes the verdict, clearances and placement into `viewer/data/scene.json`, so the 3D view and the photos always show the same placement.

## Limitations

* **The sofa is a sample model** built from boxes and rounded shapes at the product's dimensions, not a real product's 3D file.
  A real catalog would use the product's own model, scaled to its listed dimensions.
* **The AR poses are simulated** from the dataset's ground truth (see the write-up, section 7).
* **No photo shows the end wall behind the sofa**, so its position comes from SpatialLM's layout alone. SpatialLM found no door in this room.
* **The lighting was matched by hand** against one photo; the shadows are approximate.
  Rendering into other photos of the room (taken from behind the sofa) only showed the sofa's top edge, so only one photo is used.
* **One room.** The demo shows that the approach works; it does not measure how often it looks right.
