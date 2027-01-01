"""Optional fused packing kernel. Always compare against the portable implementation."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
from torch import Tensor

from round14.model import Cache


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    nvcc = os.getenv("NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    major, minor = torch.cuda.get_device_capability()
    with tempfile.TemporaryDirectory() as root:
        target = Path(root) / "pack.so"
        subprocess.run([nvcc, "-std=c++17", "-O3", f"-arch=sm_{major}{minor}",
                        "-Xcompiler=-fPIC", "-shared", str(Path(__file__).with_name("pack.cu")),
                        "-o", str(target)], check=True)
        impl = ctypes.CDLL(str(target))
    ptr = ctypes.c_void_p
    impl.pack_cuda.argtypes = [ptr, ptr, ptr, ctypes.c_int, ptr]
    impl.pack_cuda.restype = ctypes.c_int
    return impl


def fused_pack(raw: Tensor) -> Cache:
    if (raw.dtype != torch.uint8 or raw.shape[-2:] != (8, 16) or not raw.is_contiguous()
            or not raw.is_cuda or raw.numel() >= 2**31):
        raise ValueError("Expected a contiguous CUDA chunk of eight byte records")
    shape = (*raw.shape[:-2], 16)
    kept = raw.new_empty(shape)
    sums = raw.new_empty(shape, dtype=torch.float16)
    if raw.numel():
        with torch.cuda.device(raw.device):
            result = library().pack_cuda(raw.data_ptr(), kept.data_ptr(), sums.data_ptr(),
                                         raw.numel() // 128, torch.cuda.current_stream().cuda_stream)
        if result != 0:
            raise RuntimeError(f"CUDA packing error {result}")
    return Cache(kept, sums)
