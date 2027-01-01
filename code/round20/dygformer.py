"""DyGLib's two-head DyGFormer on batches of strict-history endpoint pairs.

Each side starts with its current node, followed by the last length-1 events
in increasing time order, then zero padding. DyGLib independently rounds the
two batch maxima up to patch boundaries and keeps all patches in attention.
"""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from round19.dygformer import _Merge, _TYPES, _launch, occurrences as fixed_occurrences

# DyGLib and DyGLib_TGB link-prediction best configs, and TGB-Seq (ICLR
# 2025, Tables 8 and 9). Taobao and WikiLink lack reported DyGFormer settings
# in the latter tables, so retain the 32/1/.1 DyGLib default on those graphs.
SETTINGS = {
    "Wikipedia": (32, 1, .1), "Reddit": (64, 2, .2), "LastFM": (512, 16, .1),
    "UCI": (32, 1, .1), "Flights": (256, 8, .1),
    "review": (32, 1, .1), "coin": (32, 1, .1), "flight": (32, 1, .1),
    "Flickr": (32, 1, .1), "YouTube": (32, 1, .1), "GoogleLocal": (64, 2, .1),
    "Yelp": (32, 1, .1), "Taobao": (32, 1, .1), "WikiLink": (32, 1, .1),
}


def config(name: str) -> dict:
    if name not in SETTINGS:
        raise ValueError(f"Unknown DyGFormer graph {name}")
    length, patch, dropout = SETTINGS[name]
    return dict(length=length, patch=patch, dropout=dropout, channels=50, time=100,
                layers=2, heads=2, node=172, edge=172)


# One shared table per pair. The two 16-bit counters can each hold every
# appearance on their own side (at most 512). Probe chains always terminate
# because at most half the slots can be occupied.
_COUNTS = r"""
#include <cuda_runtime.h>
__global__ void occurrences(const int *ids, int2 *result, int src, int total, int slots) {
    extern __shared__ int data[];
    int *keys = data;
    int *values = data + slots;
    const int lane = threadIdx.x, offset = blockIdx.x * total;
    for (int i = lane; i < slots; i += blockDim.x) {
        keys[i] = 0;
        values[i] = 0;
    }
    __syncthreads();
    int key = lane < total ? ids[offset + lane] : 0;
    int slot = ((unsigned(key) * 2654435761u) >> 16) & (slots - 1);
    if (key) {
        for (;;) {
            int found = atomicCAS(keys + slot, 0, key);
            if (!found || found == key) break;
            slot = (slot + 1) & (slots - 1);
        }
        atomicAdd(values + slot, lane < src ? 1 : 65536);
    }
    __syncthreads();
    if (lane < total) {
        int both = key ? values[slot] : 0;
        int left = both & 65535, right = both >> 16;
        result[offset + lane] = lane < src ? make_int2(left, right) : make_int2(right, left);
    }
}
extern "C" int count(const int *ids, int2 *out, int n, int src, int total, int slots,
                     cudaStream_t stream) {
    occurrences<<<n, ((total+31)/32)*32, 2*slots*sizeof(int), stream>>>(
        ids, out, src, total, slots);
    return cudaGetLastError();
}
"""


@lru_cache(maxsize=None)
def _engine(arch: tuple[int, int]) -> ct.CDLL:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "occurrences.cu"
        lib = path.with_suffix(".so")
        path.write_text(_COUNTS)
        subprocess.run([nvcc, "-O3", "-std=c++17", f"-arch=sm_{arch[0]}{arch[1]}",
                        "-Xcompiler=-fPIC", "-shared", str(path), "-o", str(lib)], check=True)
        obj = ct.CDLL(str(lib))
    obj.count.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 4 + [ct.c_void_p]
    obj.count.restype = ct.c_int
    return obj


def occurrences(ids: Tensor, src: int) -> Tensor:
    """Counts of each nonzero token within its own side and on the opposite side."""
    if (ids.ndim != 2 or ids.dtype != torch.int32 or not 0 < src < ids.size(1) <= 1024
            or not len(ids)):
        raise ValueError("Expected int32 source and destination token rows")
    n, total = ids.shape
    ids = ids.contiguous()
    if ids.is_cuda:
        if src == 32 and total == 64:
            return fixed_occurrences(ids.view(n, 2, 32)).view(n, total, 2)
        slots = 2 << (total - 1).bit_length()
        out = ids.new_empty(n, total, 2)
        with torch.cuda.device(ids.device):
            lib = _engine(torch.cuda.get_device_capability(ids.device))
            status = lib.count(ids.data_ptr(), out.data_ptr(), n, src, total, slots,
                               torch.cuda.current_stream(ids.device).cuda_stream)
        if status:
            raise RuntimeError(f"CUDA occurrence counting failed with status {status}")
        return out

    def count(x: Tensor) -> Tensor:
        keys = x.sort().values
        hi = torch.searchsorted(keys, ids, right=True, out_int32=True)
        lo = torch.searchsorted(keys, ids, out_int32=True)
        return hi - lo

    left, right = count(ids[:, :src]), count(ids[:, src:])
    counts = torch.stack((left, right), dim=-1)
    counts[:, src:] = counts[:, src:].flip(-1)
    return counts.masked_fill_(ids[..., None] == 0, 0)


def batch_widths(ids: Tensor, patch: int) -> tuple[int, int]:
    """When capturing a CUDA graph, supply widths in advance to avoid this sync."""
    lengths = ids.count_nonzero(-1).amax(0).tolist()
    return tuple((n + patch - 1) // patch * patch for n in lengths)


class _Block(nn.Module):
    def __init__(self, dropout: float) -> None:
        super().__init__()
        self.multi_head_attention = nn.MultiheadAttention(200, 2, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.linear_layers = nn.ModuleList((nn.Linear(200, 800), nn.Linear(800, 200)))
        self.norm_layers = nn.ModuleList((nn.LayerNorm(200), nn.LayerNorm(200)))

    def forward(self, x: Tensor) -> Tensor:
        att = self.multi_head_attention
        qkv = F.linear(self.norm_layers[0](x), att.in_proj_weight, att.in_proj_bias)
        q, k, v = qkv.view(*x.shape[:2], 3, 2, 100).permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(
            q, k, v, dropout_p=att.dropout if self.training else 0.)
        x = x + self.dropout(att.out_proj(context.transpose(1, 2).reshape_as(x)))
        hidden = self.linear_layers[0](self.norm_layers[1](x))
        return x + self.dropout(self.linear_layers[1](self.dropout(F.gelu(hidden))))


class _Backbone(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        patch, length, dropout = cfg["patch"], cfg["length"], cfg["dropout"]
        self.patch = patch
        self.time_encoder = nn.Module()
        self.time_encoder.w = nn.Linear(1, 100)
        initial = 1 / 10 ** np.linspace(0, 9, 100, dtype=np.float32)
        with torch.no_grad():
            self.time_encoder.w.weight.copy_(torch.from_numpy(initial[:, None]))
            self.time_encoder.w.bias.zero_()
        self.neighbor_co_occurrence_encoder = nn.Module()
        self.neighbor_co_occurrence_encoder.neighbor_co_occurrence_encode_layer = nn.Sequential(
            nn.Linear(1, 50), nn.ReLU(), nn.Linear(50, 50))
        self.projection_layer = nn.ModuleDict({
            "node": nn.Linear(patch * 172, 50), "edge": nn.Linear(patch * 172, 50),
            "time": nn.Linear(patch * 100, 50), "neighbor_co_occurrence": nn.Linear(patch * 50, 50),
        })
        self.transformers = nn.ModuleList(_Block(dropout) for _ in range(2))
        self.output_layer = nn.Linear(200, 172)
        self.register_buffer("values", torch.arange(length + 1).float()[:, None], persistent=False)

    def timing(self, ids: Tensor, ages: Tensor) -> Tensor:
        w = self.time_encoder.w
        if ids.is_cuda and not torch.is_grad_enabled():
            dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
            raw = torch.empty((*ids.shape, 100), device=ids.device, dtype=dtype)
            _launch("timing", (ids, ages, w.weight, w.bias, raw), ids.numel(), _TYPES.index(dtype))
        else:
            # Keep phase in float32. Explicit rounding makes the fused kernel
            # and the gradient path independent of cuBLAS's batch-size choices.
            phase = ages[..., None] * w.weight.T
            phase.add_(w.bias)
            raw = phase.cos().masked_fill_(ids[..., None] == 0, 0.)
        return self.projection_layer["time"](raw.view(len(ids), -1, 100 * self.patch))

    def forward(self, ids: Tensor, ages: Tensor, src: int) -> Tensor:
        counts = occurrences(ids, src)
        timing = self.timing(ids, ages)
        proj = self.projection_layer
        mlp = self.neighbor_co_occurrence_encoder.neighbor_co_occurrence_encode_layer
        table = mlp(self.values)
        # Each count, including zero, passes through the same learned MLP.
        # Sum the two lookups before projecting each patch.
        features = F.embedding(counts[..., 0], table) + F.embedding(counts[..., 1], table)
        co = proj["neighbor_co_occurrence"](features.view(len(ids), -1, self.patch * 50))
        # A single zero row retains gradients for all raw-feature parameters.
        raw = [p(p.weight.new_zeros(1, p.in_features)) for p in (proj["node"], proj["edge"])]
        x = torch.cat((torch.cat(raw, -1).expand(*co.shape[:2], -1), timing, co), dim=-1)
        for block in self.transformers:
            x = block(x)
        split = src // self.patch
        pooled = torch.stack((x[:, :split].mean(1), x[:, split:].mean(1)), dim=1)
        return self.output_layer(pooled).flatten(1)


class DyGFormer(nn.Sequential):
    """Score one pair per row, returning unnormalized logits of shape [B]."""

    def __init__(self, name: str) -> None:
        cfg = config(name)
        super().__init__(_Backbone(cfg), _Merge(172))
        self.length = cfg["length"]
        self.patch = cfg["patch"]

    def forward(self, ids: Tensor, ages: Tensor, widths: tuple[int, int] | None = None) -> Tensor:
        if (ids.ndim != 3 or ids.size(1) != 2 or not 0 < ids.size(2) <= self.length
                or not len(ids) or ids.dtype != torch.int32 or ids.device != ages.device
                or ages.shape != ids.shape or not ages.is_floating_point()
                or self[0].time_encoder.w.weight.dtype != torch.float32):
            raise ValueError("Expected int32[B,2,T] histories, floating ages and float32 parameters")
        src, dst = batch_widths(ids, self.patch) if widths is None else widths
        if (not all(0 < w <= self.length and w % self.patch == 0 for w in (src, dst))
                or len(ids) * (src + dst) * 100 >= 2**31 - 256):
            raise ValueError("Invalid or misaligned patch widths")

        def trim(x: Tensor) -> Tensor:
            if x.size(-1) < max(src, dst):
                x = F.pad(x, (0, max(src, dst) - x.size(-1)))
            if src == dst == x.size(-1):
                return x.flatten(1).contiguous()
            return torch.cat((x[:, 0, :src], x[:, 1, :dst]), dim=-1)

        return self[1](self[0](trim(ids), trim(ages.float()), src)).squeeze(-1)
