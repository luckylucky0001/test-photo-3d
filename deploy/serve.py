"""Optional local HTTP API around deploy/recon.py, so an agent / app can call the Mac as a reconstruction box.

    envs/mapa/bin/python deploy/serve.py --model mapanything_apache --port 8765

Runs in the foreground, binds 127.0.0.1 only, and stops with Ctrl-C. Nothing is registered with launchd /
login items / cron: it never starts by itself.

    curl -F "images=@a.jpg" -F "images=@b.jpg" -F "images=@c.jpg" http://127.0.0.1:8765/reconstruct -o room.zip
"""

import argparse
import gc
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402

from deploy.recon import MODELS, load_model, reconstruct, voxel_downsample, write_ply  # noqa: E402

ALLOWED = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
MAX_IMAGES = 64


def create_app(model_name, precision):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if precision == "auto":
        precision = "bf16" if device.type == "mps" else "fp32"
    model, norm_type = load_model(model_name, device)
    is_metric = MODELS[model_name][3]
    app = FastAPI(title="recon-bench local reconstruction")

    @app.get("/health")
    def health():
        return {"model": model_name, "metric_scale": is_metric, "device": str(device), "precision": precision}

    @app.post("/reconstruct")
    async def recon(images: list[UploadFile] = File(...)):
        if not 1 <= len(images) <= MAX_IMAGES:
            raise HTTPException(400, f"send 1..{MAX_IMAGES} images")
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, f in enumerate(images):
                ext = Path(f.filename or "").suffix.lower()
                if ext not in ALLOWED:
                    raise HTTPException(400, f"unsupported file type: {ext!r}")
                p = Path(tmp) / f"{i:04d}{ext}"  # never trust client file names for paths
                p.write_bytes(await f.read())
                paths.append(str(p))
            views, infer_s, _ = reconstruct(model, norm_type, paths, model_name, device, precision,
                                            mem_efficient=True)
            xyz = np.concatenate([v["pts"][v["mask"]] for v in views])
            rgb = np.concatenate([v["rgb"][v["mask"]] for v in views])
            xyz, rgb = voxel_downsample(xyz, rgb, 0.01)
            ply = Path(tmp) / "points.ply"
            write_ply(ply, xyz, rgb)
            cams = {images[i].filename or f"{i}": {"K": v["K"].tolist(), "cam2world": v["c2w"].tolist()}
                    for i, v in enumerate(views)}
            meta = {"model": model_name, "metric_scale": is_metric, "inference_s": infer_s, "num_points": len(xyz)}
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                z.write(ply, "points.ply")
                z.writestr("cameras.json", json.dumps(cams, indent=1))
                z.writestr("meta.json", json.dumps(meta, indent=1))
            buf.seek(0)
        # free per-request tensors: requests differ in image count, and the MPS caching allocator would
        # otherwise keep every size it has seen and the server's memory would keep growing
        del views, xyz, rgb
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        return StreamingResponse(buf, media_type="application/zip",
                                 headers={"Content-Disposition": "attachment; filename=reconstruction.zip"})

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mapanything_apache", choices=list(MODELS))
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16"],
                    help="auto = bf16 on the Mac GPU, fp32 on CPU")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    uvicorn.run(create_app(a.model, a.precision), host="127.0.0.1", port=a.port)
