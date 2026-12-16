"""AnySplat adapter for the dense N-view benchmark (geometry part only).

AnySplat = a VGGT-1B backbone (aggregator + camera head + depth head, fine-tuned with a rendering loss)
plus a Gaussian-parameter head and a CUDA splatting decoder. On macOS:
  * torch_scatter / xformers have no MPS builds -> pure-PyTorch shims in bench/shims (import path only)
  * the splatting decoder needs CUDA (gsplat) -> rendering / novel-view synthesis is NOT evaluated here
We evaluate the predicted cameras + depth, which is what the Gaussians are placed from.
The aggregator runs in bf16 exactly like upstream (its weights are stored as bf16); heads run in fp32.
"""

import os
import sys
from pathlib import Path

import torch

from bench.adapters.common import stack_images, to_mapanything_views

ROOT = Path(__file__).resolve().parents[2]
AS_ROOT = ROOT / "third_party" / "AnySplat"
SHIMS = ROOT / "bench" / "shims"


def load_anysplat():
    for p in (str(SHIMS), str(AS_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from src.model.model.anysplat import AnySplat  # noqa: E402

    return AnySplat.from_pretrained("lhjiang/anysplat")


class AnySplatWrapper(torch.nn.Module):
    def __init__(self, aggregator_dtype=None):
        super().__init__()
        self.model = load_anysplat()
        # upstream keeps the aggregator in bf16; ANYSPLAT_AGG_DTYPE=fp32 runs it in fp32 instead
        aggregator_dtype = aggregator_dtype or os.environ.get("ANYSPLAT_AGG_DTYPE", "bf16")
        self.agg_dtype = torch.float32 if aggregator_dtype == "fp32" else torch.bfloat16
        self.model.encoder.aggregator.to(self.agg_dtype)
        from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

        self._pose_dec = pose_encoding_to_extri_intri

    def forward(self, views):
        enc = self.model.encoder
        imgs = stack_images(views)  # (B,V,3,H,W) in [0,1]
        B, V, _, H, W = imgs.shape
        tokens, psi = enc.aggregator(imgs.to(self.agg_dtype), intermediate_layer_idx=enc.cfg.intermediate_layer_idx)
        tokens = [t.float() for t in tokens]
        pose_enc = enc.camera_head(tokens)[-1]
        extrinsic, intrinsic = self._pose_dec(pose_enc, (H, W))  # w2c (B,V,3,4), K (B,V,3,3)
        depth, conf = enc.depth_head(tokens, images=imgs, patch_start_idx=psi)
        pad = torch.tensor([0, 0, 0, 1], device=imgs.device, dtype=extrinsic.dtype).view(1, 1, 1, 4).repeat(B, V, 1, 1)
        c2w = torch.linalg.inv(torch.cat([extrinsic, pad], dim=2))
        return to_mapanything_views(c2w, intrinsic, depth[..., 0], conf, H, W)
