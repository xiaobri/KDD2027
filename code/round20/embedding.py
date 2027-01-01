"""Dense Adam for CRAFT's large FP32 embedding table, with deferred zero steps.

Exclude embedding.weight from the other optimizer. Call zero_grad(), prepare(seq,
dst), the usual CRAFT forward and backward, and step(). Call flush() before
evaluation or reading all weights. Save model and optimizer states together.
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


# Each block owns one distinct ID. The sorted permutation points back to the
# two lookup gradients, so no dense embedding gradient or atomic adds are needed.
CUDA = r"""
#include <cuda_runtime.h>
#include <cstdint>

__device__ inline void adam(float &w, float &m, float &v, float g, float2 bias) {
    // Match torch's FP32 fused Adam with double scalar hyperparameters.
    m = 0.9 * m + (1.0 - 0.9) * g;
    v = 0.999 * v + (1.0 - 0.999) * g * g;
    float denom = sqrtf(v) / bias.y + 1e-8;
    w -= bias.x * m / denom;
}

// Mode 0 catches up the next batch, mode 1 applies a gradient, mode 2 flushes.
template<int Mode>
__global__ void update(int n, int split, int dim, int rows, int padding, float *weight, float *avg,
                       float *sq, int *last, const int *step, const float2 *bias,
                       const int *ids, const int64_t *order, const float *src, const float *dst) {
    const int k = blockIdx.x;
    const int row = Mode == 2 ? k : ids[k];
    if (row < 0 || row >= rows || row == padding || (Mode != 2 && k && row == ids[k-1])) return;
    const int t = *step;
    const int col = threadIdx.x;
    const int64_t p = int64_t(row) * dim + col;
    if (Mode == 1) {
        if (col == 0) last[row] = t;
        if (col >= dim) return;
        float a = 0.f, b = 0.f;
        for (int j = k; j < n && ids[j] == row; ++j) {
            const int64_t i = order[j];
            if (i < split) a += src[i * dim + col];
            else b += dst[(i - split) * dim + col];
        }
        float w = weight[p], m = avg[p], v = sq[p];
        adam(w, m, v, a+b, bias[min(t, 32768)]);
        weight[p] = w; avg[p] = m; sq[p] = v;
    } else {
        __shared__ int previous;
        if (col == 0) previous = last[row];
        __syncthreads();
        // Untouched rows start at zero moments. Their weights cannot have moved.
        if (previous == 0 || previous == t) return;
        if (col == 0) last[row] = t;
        if (col >= dim) return;
        float w = weight[p], m = avg[p], v = sq[p];
        for (int i = previous + 1; i <= t; ++i) {
            // Zero-gradient Adam. FMA keeps one rounding for each decay and
            // avoids rounding 0.999 to FP32 before every multiplication.
            m = fmaf(-0.1f, m, m);
            v = fmaf(-0.001f, v, v);
            float2 b = bias[min(i, 32768)];
            w -= b.x * m / (sqrtf(v) / b.y + 1e-8f);
        }
        weight[p] = w; avg[p] = m; sq[p] = v;
    }
}

extern "C" int launch(int mode, int n, int split, int dim, int rows, int pad, float *w, float *m,
                      float *v, int *last, int *step, float2 *bias, int *ids, int64_t *order,
                      float *a, float *b, cudaStream_t stream) {
    const int block = ((dim + 31) / 32) * 32;
    auto kernel = mode == 0 ? update<0> : mode == 1 ? update<1> : update<2>;
    kernel<<<n, block, 0, stream>>>(n, split, dim, rows, pad, w, m, v, last, step, bias, ids, order, a, b);
    return cudaGetLastError();
}
"""


@lru_cache(maxsize=4)
def kernel(capability: tuple[int, int]) -> ct.CDLL:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "embedding.cu"
        lib = source.with_suffix(".so")
        source.write_text(CUDA)
        arch = "".join(map(str, capability))
        subprocess.run([nvcc, "-O3", "-std=c++17", f"-arch=sm_{arch}", "-Xcompiler", "-fPIC",
                        "--shared", str(source), "-o", str(lib)], check=True)
        dll = ct.CDLL(str(lib))
    dll.launch.argtypes = [ct.c_int] * 6 + [ct.c_void_p] * 11
    dll.launch.restype = ct.c_int
    return dll


class EmbeddingAdam:
    """One training forward of two lookups, followed by one backward and Adam step."""

    def __init__(self, embedding: nn.Embedding):
        w = embedding.weight
        if (not w.is_cuda or w.dtype != torch.float32 or not w.is_contiguous()
                or not 1 <= w.shape[1] <= 1024 or embedding.scale_grad_by_freq
                or embedding.max_norm is not None or embedding.sparse):
            raise ValueError("Expected a regular, contiguous FP32 CUDA embedding")
        self.kernel = kernel(torch.cuda.get_device_capability(w.device))
        self.weight = w.requires_grad_(False)
        self.padding = -1 if embedding.padding_idx is None else embedding.padding_idx
        self.avg = torch.zeros_like(w)
        self.sq = torch.zeros_like(w)
        self.last = torch.zeros(len(w), device=w.device, dtype=torch.int32)
        self.steps = self.last.new_zeros(())
        # Both bias corrections round to one in FP32 well before step 32768.
        t = np.arange(32769)
        b1 = (1 - .9 ** t).astype(np.float32)
        b1[0] = 1
        bias = np.column_stack((1e-4 / b1.astype(float), np.sqrt(1 - .999 ** t)))
        self.bias = torch.as_tensor(bias, device=w.device, dtype=w.dtype)
        self.ids = self.order = None
        self.zero_grad()
        self.hook = embedding.register_forward_hook(self._lookup)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.weight.grad = None
        self.grads = [None, None]
        self.inputs = ()
        self.calls = 0

    def _lookup(self, module: nn.Module, args: tuple, output: Tensor) -> Tensor:
        # Keep nn.Embedding's forward unchanged. Recording gradients at its two
        # outputs avoids materializing a vocabulary-sized backward tensor.
        if module.training and torch.is_grad_enabled():
            slot = self.calls
            if slot >= len(self.inputs) or args[0] is not self.inputs[slot]:
                raise RuntimeError("Call prepare(seq, dst) before the two CRAFT embedding lookups")
            self.calls += 1

            def record(grad: Tensor) -> None:
                self.grads[slot] = grad.contiguous()

            output.requires_grad_(True).register_hook(record)
        return output

    def _launch(self, mode: int) -> None:
        w = self.weight
        n = len(w) if mode == 2 else len(self.ids)
        split = self.inputs[0].numel() if mode == 1 else 0
        args = (w, self.avg, self.sq, self.last, self.steps, self.bias, self.ids, self.order,
                *self.grads)
        with torch.cuda.device(w.device):
            error = self.kernel.launch(mode, n, split, w.size(1), len(w), self.padding,
                                       *(x.data_ptr() if x is not None else 0 for x in args),
                                       torch.cuda.current_stream().cuda_stream)
        if error:
            raise RuntimeError(f"Embedding Adam CUDA error {error}")

    @torch.no_grad()
    def prepare(self, seq: Tensor, dst: Tensor) -> None:
        if self.inputs:
            raise RuntimeError("Previous embedding update is still pending")
        for x in (seq, dst):
            if x.dtype != torch.int32 or x.device != self.weight.device or not x.numel():
                raise ValueError("Expected nonempty int32 IDs on the embedding device")
        self.inputs = seq, dst
        self.ids, self.order = torch.sort(torch.cat((seq.reshape(-1), dst.reshape(-1))), stable=True)
        self._launch(0)

    @torch.no_grad()
    def step(self) -> None:
        if any(g is None for g in self.grads):
            raise RuntimeError("Both embedding lookups need gradients")
        self.steps.add_(1)
        self._launch(1)
        self.zero_grad()

    @torch.no_grad()
    def flush(self) -> None:
        if self.inputs:
            raise RuntimeError("Cannot flush during an embedding update")
        self._launch(2)

    def state_dict(self) -> dict[str, Tensor]:
        if self.inputs:
            raise RuntimeError("Cannot checkpoint during an embedding update")
        return dict(exp_avg=self.avg, exp_avg_sq=self.sq, last=self.last, step=self.steps)

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        dest = self.state_dict()
        if (dest.keys() != state.keys() or any(x.shape != state[k].shape or x.dtype != state[k].dtype
                                               for k, x in dest.items())):
            raise ValueError("Incompatible embedding Adam state")
        for key, x in dest.items():
            x.copy_(state[key])
