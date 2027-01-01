"""Opt-in CUDA implementation of round20.dygformer, with the same checkpoints.

Keep SDPA, dropout RNG, model parameters, and the caller's TF32 settings.
Fuse time and count features and the training GELU/dropout/bias derivative.
Forward values use the same FP32 operations. Reduction order can differ in
the gradients of the time and count encoders and feed-forward bias.
"""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from round19.dygformer import _Merge, _launch
from round20.dygformer import DyGFormer as _Reference, _Backbone, config, occurrences


_KERNELS = r"""
#include <cuda_runtime.h>

// Recompute sine instead of retaining all 100 phases per token. Explicit
// rounding of both operations matters on timestamps of order 10^7 and up.
__global__ void time_grad(const int *ids, const float *ages, const float *w, const float *b,
                          const float *dy, float2 *parts, int n) {
    const int x = threadIdx.x, y = threadIdx.y, ch = 32*blockIdx.y + x;
    const int lo = 128*blockIdx.x, hi = min(lo+128, n);
    __shared__ float2 buf[8][32];
    float dw = 0.f, db = 0.f;
    if (ch < 100) {
        const float weight = w[ch], bias = b[ch];
        for (int i = lo+y; i < hi; i += 8) {
            if (!ids[i]) continue;
            float age = ages[i];
            float phase = __fadd_rn(__fmul_rn(age, weight), bias);
            float d = -sinf(phase) * dy[100*i+ch];
            dw += __fmul_rn(d, age);
            db += d;
        }
    }
    buf[y][x] = make_float2(dw, db);
    __syncthreads();
    if (!y && ch < 100) {
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            dw += buf[j][x].x;
            db += buf[j][x].y;
        }
        parts[100*blockIdx.x+ch] = make_float2(dw, db);
    }
}

__global__ void lookup(const int2 *counts, const float *table, float *out, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n*50) return;
    int2 c = counts[i/50];
    out[i] = table[c.x*50+i%50] + table[c.y*50+i%50];
}

// Stable sort followed by segmented reduction. Most ids use keys 0 and 1,
// so split these large reductions across many blocks without atomic adds.
__global__ void count_grad(const long long *order, const int *offsets, const float *dy,
                           float *parts) {
    const int bin = blockIdx.y, x = threadIdx.x, y = threadIdx.y;
    const int start = offsets[bin], end = offsets[bin+1];
    __shared__ float buf[4][64];
    float v = 0.f;
    if (x < 50) {
        for (int i = start + blockIdx.x*4 + y; i < end; i += gridDim.x*4) {
            v += dy[(order[i]/2)*50+x];
        }
    }
    buf[y][x] = v;
    __syncthreads();
    if (!y && x < 50) {
        parts[(blockIdx.x*gridDim.y+bin)*50+x] = (v+buf[1][x])+(buf[2][x]+buf[3][x]);
    }
}

// Fuse native dropout backward, exact GELU derivative and the first
// feed-forward layer's bias reduction. Forward still uses PyTorch RNG.

__global__ void hidden_grad(const float *h, const bool *mask, const float *dy, float *dh,
                            float *parts, int n, float scale) {
    const int x = threadIdx.x, y = threadIdx.y, ch = 32*blockIdx.y + x;
    const int first = blockIdx.x * 128, last = min(first + 128, n);
    __shared__ float buf[8][32];
    float sum = 0.f;
    for (int i = first + y; i < last; i += 8) {
        int j = i * 800 + ch;
        float a = h[j], dz = mask[j] ? dy[j] * scale : 0.f;
        float cdf = .5f * (1.f + erff(a * .7071067811865475244f));
        float pdf = .39894228040143267794f * expf(-.5f * a * a);
        float grad = dz * (cdf + a * pdf);
        sum += grad;
        dh[j] = grad;
    }
    buf[y][x] = sum;
    __syncthreads();
    if (!y) {
        #pragma unroll
        for (int j = 1; j < 8; ++j) sum += buf[j][x];
        parts[800*blockIdx.x+ch] = sum;
    }
}

extern "C" int hidden_backward(const float *h, const bool *mask, const float *dy, float *dh,
                               float *parts, int n, float scale, cudaStream_t stream) {
    hidden_grad<<<dim3((n+127)/128, 25), dim3(32,8), 0, stream>>>(h, mask, dy, dh, parts, n, scale);
    return cudaGetLastError();
}

extern "C" int time_backward(const int *ids, const float *ages, const float *w, const float *b,
                             const float *dy, float2 *parts, int n, cudaStream_t stream) {
    time_grad<<<dim3((n+127)/128, 4), dim3(32,8), 0, stream>>>(ids, ages, w, b, dy, parts, n);
    return cudaGetLastError();
}

extern "C" int count_forward(const int2 *counts, const float *table, float *out, int n,
                             cudaStream_t stream) {
    lookup<<<(n*50+255)/256, 256, 0, stream>>>(counts, table, out, n);
    return cudaGetLastError();
}

extern "C" int count_backward(const long long *order, const int *offsets, const float *dy,
                              float *parts, int splits, int bins, cudaStream_t stream) {
    count_grad<<<dim3(splits, bins), dim3(64,4), 0, stream>>>(order, offsets, dy, parts);
    return cudaGetLastError();
}
"""


@lru_cache(maxsize=None)
def _engine(arch: tuple[int, int]) -> ct.CDLL:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fast_dyg.cu"
        lib = path.with_suffix(".so")
        path.write_text(_KERNELS)
        subprocess.run([nvcc, "-O3", "-std=c++17", f"-arch=sm_{arch[0]}{arch[1]}",
                        "-Xcompiler=-fPIC", "-shared", str(path), "-o", str(lib)], check=True)
        obj = ct.CDLL(str(lib))
    for name, pointers, args in (("time_backward", 6, 1), ("count_forward", 3, 1),
                                 ("count_backward", 4, 2)):
        op = getattr(obj, name)
        op.argtypes = [ct.c_void_p] * pointers + [ct.c_int] * args + [ct.c_void_p]
        op.restype = ct.c_int
    obj.hidden_backward.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_float, ct.c_void_p]
    obj.hidden_backward.restype = ct.c_int
    return obj


def _run(name: str, tensors: tuple[Tensor, ...], *args: int | float) -> None:
    device = tensors[0].device
    if any(t.device != device or not t.is_contiguous() for t in tensors):
        raise ValueError("Expected contiguous inputs on the same CUDA device")
    with torch.cuda.device(device):
        op = getattr(_engine(torch.cuda.get_device_capability(device)), name)
        status = op(*(t.data_ptr() for t in tensors), *args,
                    torch.cuda.current_stream(device).cuda_stream)
    if status:
        raise RuntimeError(f"CUDA {name} returned {status}")


class _Time(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids: Tensor, ages: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        out = ages.new_empty(*ids.shape, 100)
        _launch("timing", (ids, ages, weight, bias, out), ids.numel(), 0)
        ctx.save_for_backward(ids, ages, weight, bias)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple:
        ids, ages, weight, bias = ctx.saved_tensors
        if torch.is_grad_enabled():
            phase = ages[..., None] * weight.T + bias
            d = (-phase.sin() * grad).masked_fill(ids[..., None] == 0, 0.)
            return None, None, (d * ages[..., None]).sum((0, 1))[:, None], d.sum((0, 1))
        parts = grad.new_empty((ids.numel() + 127) // 128, 100, 2)
        _run("time_backward", (ids, ages, weight, bias, grad.contiguous(), parts), ids.numel())
        dw, db = parts.sum(0).unbind(-1)
        return None, None, dw[:, None], db


class _Counts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, counts: Tensor, table: Tensor, keys: Tensor) -> Tensor:
        out = table.new_empty(*counts.shape[:2], 50)
        _run("count_forward", (counts, table, out), counts.numel() // 2)
        ctx.save_for_backward(counts, keys)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple:
        counts, keys = ctx.saved_tensors
        bins = len(keys) - 1
        if torch.is_grad_enabled():
            d = grad.new_zeros(bins, 50)
            for idx in counts.unbind(-1):
                d = d.index_add(0, idx.flatten(), grad.reshape(-1, 50))
            return None, d, None
        ordered, order = torch.sort(counts.flatten(), stable=True)
        offsets = torch.searchsorted(ordered, keys, out_int32=True)
        splits = min(256, (order.numel() + 255) // 256)
        parts = grad.new_empty(splits, bins, 50)
        _run("count_backward", (order, offsets, grad.contiguous(), parts), splits, bins)
        return None, parts.sum(0), None


class _PackedSDPA(torch.autograd.Function):
    """Same CUTLASS SDPA, request the three gradients in pre-packed storage."""

    @staticmethod
    def forward(ctx, qkv: Tensor, p: float) -> Tensor:
        q, k, v = qkv.view(*qkv.shape[:2], 3, 2, 100).permute(2, 0, 3, 1, 4).unbind(0)
        y, lse, seed, offset = torch.ops.aten._scaled_dot_product_efficient_attention(
            q, k, v, None, True, p)
        ctx.save_for_backward(qkv, y, lse, seed, offset)
        ctx.p = p
        return y.transpose(1, 2).flatten(2)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad: Tensor) -> tuple:
        qkv, y, lse, seed, offset = ctx.saved_tensors
        b, n = qkv.shape[:2]
        q, k, v = qkv.view(b, n, 3, 2, 100).unbind(2)
        dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
            grad.reshape(b, n, 2, 100), q, k, v, None, y.transpose(1, 2), None, None,
            n, n, lse, ctx.p, seed, offset, 0, False, shared_storage_dqdkdv=True)
        if (dq.stride() == (n * 600, 600, 100, 1) and dq.storage_offset() == 0
                and dk.storage_offset() == 200 and dv.storage_offset() == 400):
            return dq.as_strided(qkv.shape, qkv.stride()), None
        return torch.stack((dq, dk, dv), 2).reshape_as(qkv), None


class _Hidden(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor, p: float) -> Tensor:
        h = F.linear(x, weight, bias)
        z, mask = torch.native_dropout(F.gelu(h), p, True)
        ctx.save_for_backward(x, weight, h, mask)
        ctx.p = p
        return z

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad: Tensor) -> tuple:
        x, weight, h, mask = ctx.saved_tensors
        dh = torch.empty_like(h)
        n = h.numel() // 800
        parts = h.new_empty((n + 127) // 128, 800)
        _run("hidden_backward", (h, mask, grad.contiguous(), dh, parts), n, 1. / (1. - ctx.p))
        db = parts.sum(0)
        dx = dh @ weight
        dw = dh.flatten(0, 1).T @ x.flatten(0, 1)
        return dx, dw, db, None


def _block(block: nn.Module, x: Tensor) -> Tensor:
    att = block.multi_head_attention
    qkv = F.linear(block.norm_layers[0](x), att.in_proj_weight, att.in_proj_bias)
    context = _PackedSDPA.apply(qkv, att.dropout)
    x = x + block.dropout(att.out_proj(context))
    l1, l2 = block.linear_layers
    hidden = _Hidden.apply(block.norm_layers[1](x), l1.weight, l1.bias, block.dropout.p)
    return x + block.dropout(l2(hidden))


class _FastBackbone(_Backbone):
    def __init__(self, cfg: dict) -> None:
        super().__init__(cfg)
        keys = torch.arange(cfg["length"] + 2, dtype=torch.int32)
        self.register_buffer("keys", keys, persistent=False)

    def forward(self, ids: Tensor, ages: Tensor, src: int) -> Tensor:
        if not ids.is_cuda or ages.requires_grad or torch.is_autocast_enabled():
            return super().forward(ids, ages, src)
        counts = occurrences(ids, src)
        proj = self.projection_layer
        w = self.time_encoder.w
        time = _Time.apply(ids, ages, w.weight, w.bias)
        timing = proj["time"](time.view(len(ids), -1, self.patch * 100))
        del time
        mlp = self.neighbor_co_occurrence_encoder.neighbor_co_occurrence_encode_layer
        features = _Counts.apply(counts, mlp(self.values), self.keys)
        co = proj["neighbor_co_occurrence"](features.view(len(ids), -1, self.patch * 50))
        del features
        raw = [p(p.weight.new_zeros(1, p.in_features)) for p in (proj["node"], proj["edge"])]
        x = torch.cat((torch.cat(raw, -1).expand(*co.shape[:2], -1), timing, co), dim=-1)
        # The packed-gradient switch is a private ATen option. Use the
        # public SDPA path outside the tested torch/CUDA environment.
        packed = (self.training and torch.is_grad_enabled() and x.numel() < 2**29
                  and torch.__version__.startswith("2.4.") and torch.version.cuda
                  and torch.backends.cuda.mem_efficient_sdp_enabled()
                  and torch.cuda.get_device_capability(ids.device)[0] >= 8)
        for block in self.transformers:
            x = _block(block, x) if packed else block(x)
        split = src // self.patch
        pooled = torch.stack((x[:, :split].mean(1), x[:, split:].mean(1)), dim=1)
        return self.output_layer(pooled).flatten(1)


class DyGFormer(_Reference):
    """A drop-in replacement for round20.dygformer.DyGFormer."""

    def __init__(self, name: str) -> None:
        cfg = config(name)
        nn.Sequential.__init__(self, _FastBackbone(cfg), _Merge(172))
        self.length, self.patch = cfg["length"], cfg["patch"]
