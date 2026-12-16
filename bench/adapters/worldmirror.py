"""HunyuanWorld-Mirror (WorldMirror) adapter for the dense N-view benchmark.

On macOS the 3D-Gaussian head needs gsplat's CUDA rasterizer, so it is disabled (enable_gs=False);
the depth / camera / point / normal heads are pure PyTorch and run on MPS. The benchmark uses the
depth + camera outputs (same protocol as VGGT / DA3 in map-anything).
"""

import sys
from pathlib import Path

import torch

from bench.adapters.common import stack_images, to_mapanything_views

WM_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "HunyuanWorld-Mirror"


def load_worldmirror(enable_gs=False, enable_norm=False, enable_pts=False):
    if str(WM_ROOT) not in sys.path:
        sys.path.insert(0, str(WM_ROOT))
    from src.models.models.worldmirror import WorldMirror  # noqa: E402

    return WorldMirror.from_pretrained(
        "tencent/HunyuanWorld-Mirror", enable_gs=enable_gs, enable_norm=enable_norm, enable_pts=enable_pts
    )


class WorldMirrorWrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = load_worldmirror()

    def forward(self, views):
        imgs = stack_images(views)  # (B,V,3,H,W) in [0,1]
        _, _, _, H, W = imgs.shape
        preds = self.model(views={"img": imgs}, cond_flags=[0, 0, 0])
        depth = preds["depth"][..., 0]  # (B,V,H,W) z-depth
        conf = preds.get("depth_conf")
        return to_mapanything_views(preds["camera_poses"], preds["camera_intrs"], depth, conf, H, W)
