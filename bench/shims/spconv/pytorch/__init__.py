"""Pure-PyTorch replacement for the subset of `spconv.pytorch` that SpatialLM's Sonata encoder uses.

spconv ships CUDA/Linux wheels only. Sonata (PTv3-style) only needs submanifold 3D convolution
(`SubMConv3d`, used as the conditional positional encoding, kernel 3, stride 1), so we implement:
  * SparseConvTensor(features, indices[b,x,y,z], spatial_shape, batch_size) + replace_feature
  * SubMConv3d with spconv-2.x weight layout [out, kx, ky, kz, in]
    out[p] = bias + sum_k W[k] @ in[p + (k - center)]     (active sites only, cross-correlation like nn.Conv3d)
Neighbour lookup = sort the linearised voxel keys once, then torch.searchsorted per kernel offset.
Works on CPU, CUDA and MPS. Set SPCONV_SHIM_FLIP=1 to use the mirrored kernel (only for validation).
"""

import itertools
import os

import torch
from torch import nn


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, indice_dict=None):
        self.features = features
        self.indices = indices
        self.spatial_shape = [int(s) for s in spatial_shape]
        self.batch_size = int(batch_size)
        self.indice_dict = {} if indice_dict is None else indice_dict

    def replace_feature(self, feature):
        return SparseConvTensor(feature, self.indices, self.spatial_shape, self.batch_size, self.indice_dict)

    @property
    def device(self):
        return self.features.device


class SparseModule(nn.Module):
    pass


def _neighbour_index(indices, spatial_shape, kernel_size):
    """Return LongTensor (K^3, N): index of the active input site at p + offset_k, or -1."""
    idx = indices.long()
    b, x, y, z = idx.unbind(1)
    r = kernel_size // 2
    d0, d1, d2 = (s + 2 * r for s in spatial_shape)

    def lin(xx, yy, zz):
        return ((b * d0 + xx) * d1 + yy) * d2 + zz

    keys = lin(x + r, y + r, z + r)
    sorted_keys, perm = torch.sort(keys)
    flip = os.environ.get("SPCONV_SHIM_FLIP", "0") == "1"
    out = []
    for i, j, k in itertools.product(range(kernel_size), repeat=3):
        dx, dy, dz = i - r, j - r, k - r
        if flip:
            dx, dy, dz = -dx, -dy, -dz
        q = lin(x + r + dx, y + r + dy, z + r + dz)
        pos = torch.searchsorted(sorted_keys, q).clamp_(max=len(sorted_keys) - 1)
        found = sorted_keys[pos] == q
        nbr = torch.where(found, perm[pos], torch.full_like(pos, -1))
        out.append(nbr)
    return torch.stack(out, 0)


class SubMConv3d(SparseModule):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1, bias=True,
                 indice_key=None, **kwargs):
        super().__init__()
        assert stride == 1 and dilation == 1, "only submanifold conv (stride 1) is supported"
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        k = self.kernel_size
        self.weight = nn.Parameter(torch.zeros(out_channels, k, k, k, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.indice_key = indice_key

    def forward(self, x: SparseConvTensor):
        key = ("subm", self.indice_key, self.kernel_size)
        nbr = x.indice_dict.get(key) if self.indice_key is not None else None
        if nbr is None:
            nbr = _neighbour_index(x.indices, x.spatial_shape, self.kernel_size)
            if self.indice_key is not None:
                x.indice_dict[key] = nbr
        feat = x.features
        w = self.weight.reshape(self.out_channels, -1, self.in_channels)  # (out, K^3, in)
        out = feat.new_zeros(feat.shape[0], self.out_channels)
        zero_row = feat.new_zeros(1, feat.shape[1])
        padded = torch.cat([feat, zero_row], 0)  # index -1 -> zero row
        for o in range(nbr.shape[0]):
            g = padded[nbr[o]]  # (N, in), -1 picks the zero row
            out = out + g @ w[:, o, :].t()
        if self.bias is not None:
            out = out + self.bias
        return x.replace_feature(out)


class _Modules:
    @staticmethod
    def is_spconv_module(module):
        return isinstance(module, SparseModule)


modules = _Modules()
