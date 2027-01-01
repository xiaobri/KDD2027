"""DyGFormer on fixed 32-token histories with zero node and edge features.

Weights follow DyGLib 3aacc36's Sequential(DyGFormer, MergeLayer). The caller
supplies ages and first-hop histories. Valid IDs start at one, padding is zero.
All candidates share the same source sequence, but attention, co-occurrences
and final predictions remain pair-specific. No candidate-to-candidate attention.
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


# A warp handles a pair. Count the appearances of each token within one
# history and across the pair without storing an N x 32 x 32 comparison mask.
_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__global__ void counts_kernel(const int *ids, int *result, int pairs, int candidates) {
    int pair = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (pair >= pairs) return;
    int b = pair / candidates;
    int src = ids[(b * (candidates + 1)) * 32 + lane];
    int dst = ids[(b + pair + 1) * 32 + lane];
    int ss = __popc(__match_any_sync(~0u, src));
    int dd = __popc(__match_any_sync(~0u, dst));
    int sd = 0, ds = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        sd += (src == __shfl_sync(~0u, dst, j));
        ds += (dst == __shfl_sync(~0u, src, j));
    }
    int2 *out = reinterpret_cast<int2 *>(result) + pair * 64 + lane;
    out[0] = src ? make_int2(ss, sd) : make_int2(0, 0);
    out[32] = dst ? make_int2(dd, ds) : make_int2(0, 0);
}

extern "C" int counts(const int *ids, int *out, int pairs, int k, cudaStream_t stream) {
    counts_kernel<<<(pairs + 7) / 8, 256, 0, stream>>>(ids, out, pairs, k);
    return cudaGetLastError();
}

// Combine phase, cosine and padding mask in a single pass. Use the same
// two float32 operations as the differentiable implementation below.
template <typename T>
__global__ void time_kernel(const int *ids, const float *ages, const float *weight,
                            const float *bias, T *out, int tokens) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int token = i / 100, j = i % 100;
    if (token >= tokens) return;
    float angle = __fadd_rn(__fmul_rn(ages[token], weight[j]), bias[j]);
    out[i] = T(ids[token] == 0 ? 0.f : cosf(angle));
}

extern "C" int timing(const int *ids, const float *ages, const float *weight,
                      const float *bias, void *out, int tokens, int type, cudaStream_t stream) {
    #define TIME(T) time_kernel<<<(tokens*100+255)/256, 256, 0, stream>>>(ids, ages, weight, \
        bias, (T*)out, tokens)
    if (type == 0) TIME(float);
    else if (type == 1) TIME(half);
    else TIME(__nv_bfloat16);
    return cudaGetLastError();
}

// Lookup already-projected occurrence embeddings. Padding has two learned
// encodings of count zero, exactly like the upstream MLP on a (0, 0) input.
template <typename T>
__global__ void pack_kernel(const int2 *counts, const T *lookup, const T *bias,
                            const T *timing, T *out, int pairs, int k) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= pairs * 4) return;
    int ch = threadIdx.x % 32, pair = row / 4, b = pair / k;
    int node = row % 4 < 2 ? b * (k + 1) : b + pair + 1;
    int2 both = counts[row * 16 + (ch & 15)];
    int index = (ch & 15) * 33 + (ch < 16 ? both.x : both.y);
    float sum = float(bias[64 + ch]);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int i1 = __shfl_sync(~0u, index, j);
        int i2 = __shfl_sync(~0u, index, j + 16);
        sum += float(lookup[i1 * 32 + ch]) + float(lookup[i2 * 32 + ch]);
    }
    T *dst = out + row * 128 + ch;
    dst[0] = bias[ch];
    dst[32] = bias[32 + ch];
    dst[64] = timing[(node * 2 + row % 2) * 32 + ch];
    dst[96] = T(sum);
}

// Tiny 4-token self-attention. Keep each 64-dimensional head in a single
// warp and evaluate the softmax in float32. No attention matrix in DRAM.
template <typename T>
__global__ void attention_kernel(const T *qkv, T *out, int pairs) {
    int head = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (head >= pairs * 2) return;
    int lane = threadIdx.x % 32, first = head % 2 * 64 + lane;
    qkv += (head / 2) * 4 * 384 + first;
    out += (head / 2) * 4 * 128 + first;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float q0 = float(qkv[384*i]), q1 = float(qkv[384*i+32]);
        float weights[4], highest = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float d = q0 * float(qkv[384*j+128]) + q1 * float(qkv[384*j+160]);
            #pragma unroll
            for (int s = 16; s; s >>= 1) d += __shfl_xor_sync(~0u, d, s);
            weights[j] = d * 0.125f;
            highest = fmaxf(highest, weights[j]);
        }
        float norm = 0, v0 = 0, v1 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = __expf(weights[j] - highest);
            v0 += a * float(qkv[384*j+256]);
            v1 += a * float(qkv[384*j+288]);
            norm += a;
        }
        out[128*i] = T(v0 / norm);
        out[128*i+32] = T(v1 / norm);
    }
}

extern "C" int pack(const int2 *counts, const void *lookup, const void *bias, const void *timing,
                    void *out, int n, int k, int type, cudaStream_t stream) {
    #define PACK(T) pack_kernel<<<(n+1)/2, 256, 0, stream>>>(counts, (const T*)lookup, \
        (const T*)bias, (const T*)timing, (T*)out, n, k)
    if (type == 0) PACK(float);
    else if (type == 1) PACK(half);
    else PACK(__nv_bfloat16);
    return cudaGetLastError();
}

extern "C" int attention(const void *qkv, void *out, int n, int type, cudaStream_t stream) {
    #define ATT(T) attention_kernel<<<(n+3)/4, 256, 0, stream>>>((const T*)qkv, (T*)out, n)
    if (type == 0) ATT(float);
    else if (type == 1) ATT(half);
    else ATT(__nv_bfloat16);
    return cudaGetLastError();
}
"""


@lru_cache(maxsize=None)
def _engine(arch: tuple[int, int]) -> ct.CDLL:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    with tempfile.TemporaryDirectory() as tmp:
        cu, lib = Path(tmp) / "dygformer.cu", Path(tmp) / "dygformer.so"
        cu.write_text(_CUDA)
        subprocess.run([nvcc, "-std=c++17", "-O3", f"-arch=sm_{arch[0]}{arch[1]}",
                        "-Xcompiler=-fPIC", "-shared", str(cu), "-o", str(lib)], check=True)
        dll = ct.CDLL(str(lib))
    for name, pointers, args in (("counts", 2, 2), ("timing", 5, 2), ("pack", 5, 3),
                                 ("attention", 2, 2)):
        op = getattr(dll, name)
        op.argtypes = [ct.c_void_p] * pointers + [ct.c_int] * args + [ct.c_void_p]
        op.restype = ct.c_int
    return dll


def _launch(name: str, tensors: tuple[Tensor, ...], *args: int) -> None:
    device = tensors[0].device
    if any(t.device != device or not t.is_contiguous() for t in tensors):
        raise ValueError("Expected contiguous inputs on the same CUDA device")
    with torch.cuda.device(device):
        dll = _engine(torch.cuda.get_device_capability(device))
        status = getattr(dll, name)(*(t.data_ptr() for t in tensors), *args,
                                    torch.cuda.current_stream(device).cuda_stream)
    if status:
        raise RuntimeError(f"DyGFormer CUDA {name} returned {status}")


def occurrences(ids: Tensor) -> Tensor:
    """Return [batch*candidates, 4 patches, 16 positions, (self, other)]."""
    b, nodes, length = ids.shape
    if nodes < 2 or length != 32 or ids.dtype != torch.int32 or not b:
        raise ValueError("Expected int32[B, 1+K, 32]")
    n = b * (nodes - 1)
    if ids.is_cuda and torch.cuda.get_device_capability(ids.device)[0] >= 7:
        result = ids.new_empty(n, 4, 16, 2)
        _launch("counts", (ids.contiguous(), result), n, nodes - 1)
        return result
    own = (ids.unsqueeze(-1) == ids.unsqueeze(-2)).sum(-1, dtype=torch.int32)
    cross = ids[:, :1, :, None] == ids[:, 1:, None, :]
    src = torch.stack((own[:, :1].expand_as(own[:, 1:]), cross.sum(-1, dtype=torch.int32)), -1)
    dst = torch.stack((own[:, 1:], cross.sum(-2, dtype=torch.int32)), -1)
    src.masked_fill_(ids[:, :1, :, None] == 0, 0)
    dst.masked_fill_(ids[:, 1:, :, None] == 0, 0)
    return torch.cat((src, dst), 2).reshape(n, 4, 16, 2)


_TYPES = (torch.float32, torch.float16, torch.bfloat16)


class _Transformer(nn.Module):
    def __init__(self, dropout: float) -> None:
        super().__init__()
        self.multi_head_attention = nn.MultiheadAttention(128, 2, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.linear_layers = nn.ModuleList((nn.Linear(128, 512), nn.Linear(512, 128)))
        self.norm_layers = nn.ModuleList((nn.LayerNorm(128), nn.LayerNorm(128)))

    def forward(self, x: Tensor, fast: bool) -> Tensor:
        mha = self.multi_head_attention
        qkv = F.linear(self.norm_layers[0](x), mha.in_proj_weight, mha.in_proj_bias)
        if fast:
            att = qkv.new_empty(x.shape)
            _launch("attention", (qkv, att), len(x), _TYPES.index(qkv.dtype))
        else:
            q, k, v = qkv.view(len(x), 4, 3, 2, 64).permute(2, 0, 3, 1, 4).unbind(0)
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=mha.dropout if self.training else 0.)
            att = y.transpose(1, 2).reshape_as(x)
        x = x + self.dropout(mha.out_proj(att))
        hidden = self.linear_layers[0](self.norm_layers[1](x))
        return x + self.dropout(self.linear_layers[1](self.dropout(F.gelu(hidden))))


class _Backbone(nn.Module):
    def __init__(self, dropout: float, node_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.time_encoder = nn.Module()
        self.time_encoder.w = nn.Linear(1, 100)
        initial = 1 / 10 ** np.linspace(0, 9, 100, dtype=np.float32)
        with torch.no_grad():
            self.time_encoder.w.weight.copy_(torch.from_numpy(initial[:, None]))
            self.time_encoder.w.bias.zero_()
        self.neighbor_co_occurrence_encoder = nn.Module()
        self.neighbor_co_occurrence_encoder.neighbor_co_occurrence_encode_layer = nn.Sequential(
            nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 32))
        self.projection_layer = nn.ModuleDict({
            "node": nn.Linear(16 * node_dim, 32), "edge": nn.Linear(16 * edge_dim, 32),
            "time": nn.Linear(1600, 32), "neighbor_co_occurrence": nn.Linear(512, 32),
        })
        self.transformers = nn.ModuleList(_Transformer(dropout) for _ in range(2))
        self.output_layer = nn.Linear(128, node_dim)
        self.register_buffer("values", torch.arange(33).float().view(-1, 1), persistent=False)

    def forward(self, ids: Tensor, ages: Tensor, fast: bool) -> Tensor:
        b, nodes, _ = ids.shape
        k = nodes - 1
        counts = occurrences(ids)
        proj = self.projection_layer
        # Phase differences can exceed the finite range of float16. Keep the
        # time encoder in float32 even when the attention blocks use AMP.
        encoder = self.time_encoder.w
        if fast:
            dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
            time = torch.empty((b, nodes, 2, 1600), dtype=dtype, device=ids.device)
            _launch("timing", (ids.contiguous(), ages.float().contiguous(), encoder.weight,
                               encoder.bias, time), ids.numel(), _TYPES.index(dtype))
        else:
            with torch.autocast(ids.device.type, enabled=False):
                # A one-input GEMM may switch between fused and separate
                # multiply/add by batch size. A one-ULP phase change matters
                # at long ages, so prescribe both roundings in every path.
                phase = ages.float().unsqueeze(-1) * encoder.weight.T
                phase.add_(encoder.bias)
                time = phase.cos().masked_fill_(ids.unsqueeze(-1) == 0, 0.).view(b, nodes, 2, 1600)
                del phase
        timing = proj["time"](time)
        del time
        mlp = self.neighbor_co_occurrence_encoder.neighbor_co_occurrence_encode_layer
        encoded = mlp(self.values)
        co = proj["neighbor_co_occurrence"]
        if fast:
            # Linearity permits projecting each of the 33 distinct MLP outputs
            # at each of the 16 positions before any pair-specific lookups.
            lookup = (encoded @ co.weight.view(32, 16, 32).permute(1, 2, 0)).contiguous()
            bias = torch.cat((proj["node"].bias, proj["edge"].bias, co.bias)).to(timing.dtype)
            x = timing.new_empty(b * k, 4, 128)
            _launch("pack", (counts, lookup.to(timing.dtype), bias, timing, x), len(x), k,
                    _TYPES.index(timing.dtype))
        else:
            features = F.embedding(counts, encoded).sum(dim=-2)
            co_patch = co(features.flatten(-2))
            src = timing[:, :1].expand(-1, k, -1, -1)
            time_patch = torch.cat((src, timing[:, 1:]), 2).reshape(b * k, 4, 32)
            # Keep zero gradients on unused raw-feature weights for optimizers.
            biases = [p(p.weight.new_zeros(1, p.in_features)) for p in (proj["node"], proj["edge"])]
            constant = torch.cat(biases, -1).expand(b * k, 4, 64)
            x = torch.cat((constant, time_patch, co_patch), -1)
        for block in self.transformers:
            x = block(x, fast)
        return self.output_layer(x.view(b * k, 2, 2, 128).mean(2)).flatten(1)


class _Merge(nn.Module):
    def __init__(self, node_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2 * node_dim, node_dim)
        self.fc2 = nn.Linear(node_dim, 1)

    def forward(self, pair: Tensor) -> Tensor:
        return self.fc2(F.relu(self.fc1(pair)))


class DyGFormer(nn.Sequential):
    """Fixed two-patch DyGFormer with DyGLib-compatible state_dict keys."""

    def __init__(self, dropout: float = .1, node_dim: int = 172, edge_dim: int = 172,
                 fast_eval: bool = True) -> None:
        super().__init__(_Backbone(dropout, node_dim, edge_dim), _Merge(node_dim))
        self.fast_eval = fast_eval

    def forward(self, ids: Tensor, ages: Tensor) -> Tensor:
        if (ids.ndim != 3 or ages.shape != ids.shape or ids.device != ages.device
                or not ages.is_floating_point() or ids.numel() * 100 >= 2**31 - 256
                or self[0].time_encoder.w.weight.dtype != torch.float32):
            raise ValueError("Expected histories and floating-point ages of matching shape")
        fast = (self.fast_eval and ids.is_cuda and not self.training and not torch.is_grad_enabled()
                and torch.cuda.get_device_capability(ids.device)[0] >= 7)
        return self[1](self[0](ids, ages, fast)).reshape(len(ids), ids.size(1) - 1)
