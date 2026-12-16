"""Minimal pure-PyTorch stand-in for the parts of `torch_scatter` AnySplat uses (scatter_add / scatter_max /
scatter_mean along dim 0 or any dim). torch_scatter has no macOS/MPS wheels; torch.scatter_reduce covers it."""

import torch


def _expand_index(index, src, dim):
    dim = dim % src.dim()
    if index.dim() == src.dim():
        return index
    shape = [1] * src.dim()
    shape[dim] = -1
    return index.view(shape).expand_as(src)


def _out_size(index, dim_size):
    return int(index.max().item()) + 1 if dim_size is None else dim_size


def scatter_add(src, index, dim=-1, out=None, dim_size=None):
    dim = dim % src.dim()
    idx = _expand_index(index, src, dim)
    shape = list(src.shape)
    shape[dim] = _out_size(index, dim_size)
    res = torch.zeros(shape, dtype=src.dtype, device=src.device) if out is None else out
    return res.scatter_add_(dim, idx, src)


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    return scatter_add(src, index, dim, out, dim_size)


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    s = scatter_add(src, index, dim, out, dim_size)
    ones = torch.ones_like(src)
    c = scatter_add(ones, index, dim, None, dim_size).clamp(min=1)
    return s / c


def scatter_max(src, index, dim=-1, out=None, dim_size=None):
    """Returns (max_values, argmax) like torch_scatter."""
    dim = dim % src.dim()
    idx = _expand_index(index, src, dim)
    shape = list(src.shape)
    shape[dim] = _out_size(index, dim_size)
    init = torch.full(shape, float("-inf"), dtype=src.dtype, device=src.device)
    vmax = init.scatter_reduce(dim, idx, src, reduce="amax", include_self=True)
    # argmax: position (along dim) of an element equal to the max of its group
    pos = torch.arange(src.shape[dim], device=src.device)
    pshape = [1] * src.dim()
    pshape[dim] = -1
    pos = pos.view(pshape).expand_as(src)
    is_max = src == vmax.gather(dim, idx)
    big = torch.full_like(pos, src.shape[dim])
    cand = torch.where(is_max, pos, big)
    arg = torch.full(shape, src.shape[dim], dtype=torch.long, device=src.device)
    arg = arg.scatter_reduce(dim, idx, cand, reduce="amin", include_self=True)
    vmax = torch.where(torch.isinf(vmax), torch.zeros_like(vmax), vmax)
    return vmax, arg


def scatter_min(src, index, dim=-1, out=None, dim_size=None):
    v, a = scatter_max(-src, index, dim, out, dim_size)
    return -v, a


def segment_csr(src, indptr, out=None, reduce="sum"):
    """Reduce consecutive segments src[indptr[i]:indptr[i+1]] along dim 0 (1-D indptr only)."""
    counts = indptr[1:] - indptr[:-1]
    seg = torch.repeat_interleave(torch.arange(len(counts), device=src.device), counts)
    n = len(counts)
    if reduce in ("sum", "add"):
        return scatter_add(src, seg, dim=0, dim_size=n)
    if reduce == "mean":
        return scatter_mean(src, seg, dim=0, dim_size=n)
    if reduce == "max":
        return scatter_max(src, seg, dim=0, dim_size=n)[0]
    if reduce == "min":
        return scatter_min(src, seg, dim=0, dim_size=n)[0]
    raise ValueError(reduce)
