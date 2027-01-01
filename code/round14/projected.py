"""Evaluate Projected Split with the encoder-dependent distance."""
import argparse
import time

import numpy as np
import torch

from round5.run import normalize
from round7.data import SIZES, folder as queries
from round7.run import metrics
from round8.run import SEEDS
from round10.run import init_device
from round11.evaluate import save, sequence_reciprocal
from round13.evaluate import ranks_file
from round13.train import GRAPHS, panel
from round14.count import OUT
from round14.evaluate import models
from round14.model import aggregate, projected_pack


@torch.inference_mode()
def run(name: str, seeds: list[int], smoke: bool) -> None:
    started = time.monotonic()
    nets, mean, scale = models(name, seeds)
    data, paths = panel(name, "test", False)
    n = min(1024, len(data)) if smoke else len(data)
    mult = np.load(queries(name) / "test_mult.npy")[:n]
    block = 2048 if data.shape[1] == 101 else 8192
    root = OUT / name
    rr = np.empty((len(nets), 2, n), np.float64)
    errors = np.empty((len(nets), n, 4), np.float32)
    for i in range(0, n, block):
        sl = slice(i, min(i+block, n))
        x, raw = normalize(data[sl].cuda(), mean, scale), paths[sl].cuda()
        large = raw[..., 2, 0] != 0
        scores, err = [], []
        for net, _ in nets:
            base = net.mix(x)
            cache = projected_pack(raw, net)
            wide = net.aggregate(raw)
            split = aggregate(net, cache)
            a = net.scorer(torch.cat((base, wide), -1)).squeeze(-1)
            b = net.scorer(torch.cat((base, split), -1)).squeeze(-1)
            scores.append(torch.stack((a, b)))
            gap = (b - a).abs()
            rep = torch.linalg.vector_norm(split - wide, dim=-1)
            err.append(torch.stack((gap.sum(1), rep.sum(1), (gap*large).sum(1),
                                    (rep*large).sum(1)), 1))
        errors[:, sl] = torch.stack(err).cpu().numpy()
        for s, values in enumerate(torch.stack(scores).cpu().numpy()):
            for j, z in enumerate(values):
                rr[s, j, sl] = (metrics(name, z, mult[sl]) if name in SIZES else
                                sequence_reciprocal(z, mult[sl]))
        if i % (block*128) == 0:
            print(name, seeds, sl.stop, n, round(time.monotonic()-started, 2), flush=True)
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite comparison")
    for s, seed in enumerate(seeds):
        old = ranks_file(name, "fixed", seed, local=name in SIZES)
        np.testing.assert_array_equal(rr[s, 0], np.load(old, mmap_mode="r")[:n])
        print(name, seed, np.average(rr[s, 1], weights=mult), flush=True)
        if not smoke:
            save(root / f"projected_errors_{seed}.npy", errors[s])
            save(root / f"projected_{seed}.npy", rr[s, 1])
    print("seconds", time.monotonic()-started, "peak GiB", torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=GRAPHS)
    parser.add_argument("seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    init_device()
    run(args.name, args.seeds, args.smoke)
