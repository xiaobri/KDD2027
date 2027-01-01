"""Benchmark five frozen scoring rules with prepacked inputs and on-demand packing."""
import argparse
from collections.abc import Callable
import json
import time

import numpy as np
import torch
from torch import Tensor

from round5.run import normalize
from round9.model import PathRanker
from round10.run import init_device
from round11.train import NEW
from round12.timing import BATCH, ROWS
from round13.evaluate import fitted
from round13.model import pack as mean_pack
from round13.train import panel
from round14.count import OUT
from round14.cuda import fused_pack
from round14.model import Cache, pack, projected_pack, score

METHODS = ("wide", "mean", "recent", "split", "projected")
REGIMES = ("cached_gpu", "inline_gpu", "cached_host", "pack_only")
SLICES = tuple(slice(i, i+BATCH) for i in range(0, ROWS, BATCH))
Payload = Tensor | Cache


def prepare(method: str, raw: Tensor, wide: PathRanker) -> Payload:
    if method == "wide":
        return raw
    if method == "mean":
        return mean_pack(raw)
    if method == "recent":
        # The first slot is the most recent record, or zero on an empty row.
        return Cache(raw[..., 0, :].contiguous(), raw[..., 1:, :].sum(-2, dtype=torch.float32).half())
    if method == "split":
        return fused_pack(raw)
    if method == "projected":
        return projected_pack(raw, wide)
    raise ValueError(method)


def pinned(data: Payload) -> Payload:
    if isinstance(data, Cache):
        return Cache(*(t.cpu().pin_memory() for t in data))
    return data.cpu().pin_memory()


def upload(data: Payload) -> Payload:
    if isinstance(data, Cache):
        return Cache(*(t.cuda(non_blocking=True) for t in data))
    return data.cuda(non_blocking=True)


def measure(methods: tuple[str, ...], run: Callable[[str], None], repeats: int) -> dict:
    """Rotate order through every start position for both warm-up and measurement."""
    if repeats % len(methods):
        raise ValueError("Incomplete rotation")
    times = np.empty((repeats, len(methods)))
    peaks = np.zeros_like(times, dtype=np.int64)
    for rep in range(-len(methods), repeats):
        for col in np.roll(np.arange(len(methods)), rep):
            method = methods[col]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start = time.perf_counter()
            run(method)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if rep >= 0:
                times[rep, col] = elapsed
                peaks[rep, col] = torch.cuda.max_memory_allocated() - before
    results = {}
    for col, method in enumerate(methods):
        t = times[:, col]
        summary = dict(seconds=t.tolist(), lists_per_second=float(ROWS / np.median(t)),
                       ms_per_batch=float(1000 * np.median(t) / len(SLICES)),
                       peak_extra_bytes=int(peaks[:, col].max()))
        if "wide" in methods:
            ratios = times[:, methods.index("wide")] / t
            summary["wide_ratio_quartiles"] = np.quantile(ratios, [.25, .5, .75]).tolist()
        results[method] = summary
        print(method, round(summary["lists_per_second"]), "lists/s", round(summary["ms_per_batch"], 4),
              "ms/batch", round(summary["peak_extra_bytes"]/2**20, 2), "MiB",
              summary.get("wide_ratio_quartiles", []), flush=True)
    return dict(warmup=len(methods), repeats=repeats, methods=results)


@torch.inference_mode()
def benchmark(name: str) -> None:
    wide, mu, scale = fitted(name, "fixed", 0)
    centroid, other_mu, other_scale = fitted(name, "swap", 0)
    torch.testing.assert_close(wide.state_dict(), centroid.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close((mu, scale), (other_mu, other_scale), rtol=0, atol=0)
    features, records = panel(name, "test", False)
    idx = torch.linspace(0, len(features)-1, ROWS, dtype=torch.float64).round().long()
    x_host = features[idx].pin_memory()
    x = x_host.cuda()
    raw = records[idx].cuda()
    gpu = {key: [prepare(key, raw[sl], wide) for sl in SLICES] for key in METHODS}
    for i, sl in enumerate(SLICES):
        for key in ("recent", "split"):
            torch.testing.assert_close(gpu[key][i], pack(raw[sl], recent=key == "recent"),
                                       atol=0, rtol=0)
        for key in ("recent", "split", "projected"):
            c = gpu[key][i]
            torch.testing.assert_close(c.sums.float() + c.kept.float(), gpu["mean"][i].float(),
                                       atol=0, rtol=0)
    host = {key: [pinned(data) for data in gpu[key]] for key in METHODS}
    out_cpu = torch.empty(x.shape[:2], pin_memory=True)
    out_gpu = torch.empty_like(out_cpu, device="cuda")

    def forward(key: str, regime: str) -> None:
        transfer = regime == "cached_host"
        out = out_cpu if transfer else out_gpu
        for i, sl in enumerate(SLICES):
            if transfer:
                batch = x_host[sl].cuda(non_blocking=True)
                p = upload(host[key][i])
            else:
                batch = x[sl]
                p = prepare(key, raw[sl], wide) if regime == "inline_gpu" else gpu[key][i]
            batch = normalize(batch, mu, scale)
            if key == "wide":
                z = wide(batch, p)
            elif key == "mean":
                z = centroid(batch, p)
            else:
                z = score(wide, batch, p)
            out[sl].copy_(z, non_blocking=True)

    def pack_all(key: str) -> None:
        for sl in SLICES:
            prepare(key, raw[sl], wide)

    for key in METHODS:
        forward(key, "cached_gpu")
        expected = out_gpu.cpu()
        if not expected.isfinite().all():
            raise ValueError("Nonfinite score")
        forward(key, "inline_gpu")
        torch.testing.assert_close(out_gpu.cpu(), expected, atol=0, rtol=0)
        forward(key, "cached_host")
        torch.cuda.synchronize()
        torch.testing.assert_close(out_cpu, expected, atol=0, rtol=0)
    info = dict(graph=name, seed=0, rows=ROWS, batch=BATCH, candidates=x.shape[1],
                device=torch.cuda.get_device_name(), torch=torch.__version__,
                tf32=torch.backends.cuda.matmul.allow_tf32, cuda=torch.version.cuda,
                positions=idx.tolist(), regimes={})
    for regime in REGIMES:
        print(name, regime, flush=True)
        if regime == "pack_only":
            result = measure(METHODS[1:], pack_all, 32)
        else:
            result = measure(METHODS, lambda key: forward(key, regime), 30)
        info["regimes"][regime] = result
    path = OUT / name / "timing.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=NEW)
    args = parser.parse_args()
    init_device()
    for graph in args.graphs:
        benchmark(graph)
