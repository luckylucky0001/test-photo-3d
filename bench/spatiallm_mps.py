"""SpatialLM (structured indoor layout from a point cloud) on Apple Silicon.

Upstream inference.py hard-codes CUDA and needs spconv + flash-attn + torch_scatter. Here:
  * bench/shims provides pure-PyTorch spconv.SubMConv3d / torch_scatter (validated vs nn.Conv3d)
  * Sonata is built with enable_flash=False (its official non-flash attention path)
  * point backbone fp32, LLM in --dtype (bf16 default, like upstream), device = mps
  * generation without the threaded streamer (upstream's 20 s streamer timeout is too tight on a laptop)

Usage:
  envs/spatiallm/bin/python bench/spatiallm_mps.py --pcd data/spatiallm_testset/pcd --out results/spatiallm/pred
  envs/spatiallm/bin/python bench/spatiallm_mps.py --pcd my_room.ply --out my_room_layout.txt
"""

import argparse
import gc
import glob
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLM = ROOT / "third_party" / "SpatialLM"
sys.path.insert(0, str(ROOT / "bench" / "shims"))
sys.path.insert(0, str(SLM))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, set_seed  # noqa: E402

import spatiallm.model.sonata_encoder as sonata_encoder  # noqa: E402
from inference import DETECT_TYPE_PROMPT, preprocess_point_cloud  # noqa: E402
from spatiallm import Layout  # noqa: E402
from spatiallm.pcd import cleanup_pcd, get_points_and_colors, load_o3d_pcd  # noqa: E402

_orig_init = sonata_encoder.Sonata.__init__


def _sonata_init_no_flash(self, *a, **k):
    k["enable_flash"] = False
    _orig_init(self, *a, **k)


sonata_encoder.Sonata.__init__ = _sonata_init_no_flash


def load_model(model_path, dtype="bfloat16", device=None):
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=getattr(torch, dtype))
    model.to(device)
    model.set_point_backbone_dtype(torch.float32)
    model.eval()
    return tok, model


@torch.no_grad()
class RepeatedBoxGuard(StoppingCriteria):
    """Stops generation when the model starts writing the same box over and over (a greedy-decoding failure mode:
    7 of the 107 test scenes looped on one identical Bbox line until the 4096-token cap, ~60 s on the Mac GPU).
    `tripped` tells the caller to retry, e.g. with fixed-seed sampling."""

    def __init__(self, tok, prompt_len, repeats=3, every=16, window=400):
        self.tok, self.prompt_len, self.repeats, self.every, self.window = tok, prompt_len, repeats, every, window
        self.tripped = False

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[1] - self.prompt_len
        if n < 64 or n % self.every:
            return False
        text = self.tok.decode(input_ids[0, -self.window:], skip_special_tokens=True)
        boxes = [ln.split("=", 1)[1] for ln in text.splitlines()[:-1] if "=Bbox(" in ln]  # complete lines only
        last = boxes[-self.repeats:]
        self.tripped = len(last) == self.repeats and len(set(last)) == 1
        return self.tripped


def predict_layout(model, tok, pcd_path, detect_type="all", categories=(), seed=0, cleanup=True,
                   temperature=0.6, top_p=0.95, top_k=10, max_new_tokens=4096, greedy=False, guard=False):
    """Official decoding is sampling (temperature 0.6, top-p 0.95, top-k 10); greedy=True makes it deterministic.
    guard=True stops a repetition loop early (see RepeatedBoxGuard); the returned layout then has guard_tripped=True.
    The benchmark runs never set it."""
    num_bins = model.config.point_config["num_bins"]
    pc = load_o3d_pcd(pcd_path)
    grid_size = Layout.get_grid_size(num_bins)
    if cleanup:
        pc = cleanup_pcd(pc, voxel_size=grid_size)
    points, colors = get_points_and_colors(pc)
    min_extent = np.min(points, axis=0)
    input_pcd = preprocess_point_cloud(points, colors, grid_size, num_bins)

    code_template = (SLM / "code_template.txt").read_text()
    task_prompt = DETECT_TYPE_PROMPT[detect_type]
    if detect_type != "arch" and categories:
        task_prompt = task_prompt.replace("boxes", ", ".join(categories))
    prompt = f"<|point_start|><|point_pad|><|point_end|>{task_prompt} The reference code is as followed: {code_template}"
    if model.config.model_type == "spatiallm_qwen":
        conv = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": prompt}]
    else:
        conv = [{"role": "user", "content": prompt}]
    input_ids = tok.apply_chat_template(conv, add_generation_prompt=True, return_tensors="pt").to(model.device)
    if seed >= 0:
        set_seed(seed)
    g = RepeatedBoxGuard(tok, input_ids.shape[1]) if guard else None
    out = model.generate(
        input_ids=input_ids,
        point_clouds=input_pcd,
        max_new_tokens=max_new_tokens,
        **({"stopping_criteria": [g]} if g else {}),
        use_cache=True,
        num_beams=1,
        **({"do_sample": False, "temperature": None, "top_p": None, "top_k": None} if greedy else
           {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k}),
    )
    text = tok.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
    layout = Layout(text)
    layout.undiscretize_and_unnormalize(num_bins=num_bins)
    layout.translate(min_extent)
    layout.guard_tripped = bool(g and g.tripped)
    return layout, int(out.shape[1] - input_ids.shape[1]), len(points)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcd", required=True, help=".ply file or folder of .ply")
    ap.add_argument("--out", required=True, help=".txt file or folder")
    ap.add_argument("--model", default="manycore-research/SpatialLM1.1-Qwen-0.5B")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--detect-type", default="all", choices=list(DETECT_TYPE_PROMPT))
    ap.add_argument("--category", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--greedy", action="store_true", help="deterministic decoding instead of the official sampling")
    ap.add_argument("--device", default=None, choices=["mps", "cpu", "cuda"], help="default: mps if available")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = torch default)")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    tok, model = load_model(args.model, args.dtype, args.device)
    files = [args.pcd] if os.path.isfile(args.pcd) else sorted(glob.glob(os.path.join(args.pcd, "*.ply")))
    if args.limit:
        files = files[: args.limit]
    timing_log = None if args.out.endswith(".txt") else os.path.join(args.out, "_timings.jsonl")
    for f in files:
        out_path = args.out if args.out.endswith(".txt") else os.path.join(args.out, Path(f).stem + ".txt")
        if os.path.exists(out_path) and not args.out.endswith(".txt"):
            continue
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        if model.device.type == "mps":
            torch.mps.synchronize()
        t = time.time()
        layout, n_tok, n_pts = predict_layout(model, tok, f, args.detect_type, args.category, args.seed, greedy=args.greedy)
        if model.device.type == "mps":
            torch.mps.synchronize()
        dt = time.time() - t
        Path(out_path).write_text(layout.to_language_string())
        mem = torch.mps.driver_allocated_memory() / 1e9 if model.device.type == "mps" else float("nan")
        row = {"scene": Path(f).stem, "seconds": dt, "new_tokens": n_tok, "points": n_pts, "mps_driver_gb": mem}
        if timing_log:
            with open(timing_log, "a") as fh:  # per scene, so an interrupted run keeps its timings
                fh.write(json.dumps(row) + "\n")
        print(f"{Path(f).stem}: {dt:.1f}s, {n_tok} tokens ({n_tok / dt:.1f} tok/s), {n_pts} pts, "
              f"MPS {mem:.1f} GB", flush=True)
        # Point clouds differ in size from scene to scene; without this the MPS caching allocator keeps every
        # size it has seen and a 107-scene run grows to a 27 GB footprint and starts swapping.
        del layout
        gc.collect()
        if model.device.type == "mps":
            torch.mps.empty_cache()

if __name__ == "__main__":
    main()
