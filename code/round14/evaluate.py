"""Evaluate frozen single-graph rankers and the newly fitted count control."""
import argparse
import time

import numpy as np
import torch
from torch import Tensor

from round5.run import normalize
from round7.data import SIZES, folder as queries
from round7.run import metrics
from round8.run import SEEDS
from round10.run import init_device
from round11.evaluate import save, sequence_reciprocal
from round11.verify import independent
from round13.evaluate import fitted, ranks_file
from round13.model import compress
from round13.train import GRAPHS, panel
from round14.count import OUT, count_code, load
from round14.cuda import fused_pack
from round14.model import aggregate, pack

ARMS = ("wide", "mean", "recent", "split", "count")
APPROX = ARMS[1:4]


def models(name: str, seeds: list[int]) -> tuple[list, Tensor, Tensor]:
    mu, sc = independent(name)
    nets = []
    for seed in seeds:
        wide, mean, scale = fitted(name, "fixed", seed, local=name in SIZES)
        baseline, u, v = load(name, seed, False, "cuda")
        torch.testing.assert_close(u, mean, rtol=0, atol=0)
        torch.testing.assert_close(v, scale, rtol=0, atol=0)
        np.testing.assert_allclose(mean.cpu().numpy(), mu, rtol=2e-6, atol=1e-7)
        np.testing.assert_allclose(scale.cpu().numpy(), sc, rtol=2e-6, atol=1e-7)
        if nets:
            torch.testing.assert_close(mean, ref_mean, rtol=0, atol=0)
            torch.testing.assert_close(scale, ref_scale, rtol=0, atol=0)
        else:
            ref_mean, ref_scale = mean, scale
        nets.append((wide, baseline))
    return nets, ref_mean, ref_scale


def chunk(x: Tensor, raw: Tensor, nets: list, fused: bool, audit: bool) -> tuple:
    selected = fused_pack(raw) if fused else pack(raw)
    if audit and fused:
        torch.testing.assert_close(selected, pack(raw), atol=0, rtol=0)
    first = pack(raw, recent=True)
    code = count_code(raw)
    total = selected.sums.float() + selected.kept.float()
    size = total[..., 0] / 255
    large = size >= 3
    # Quantized rank codes can tie even for distinct records.
    rank_code_changed = (selected.kept[..., 1] != first.kept[..., 1]) & large
    info = torch.stack((large.sum(1), rank_code_changed.sum(1), size.max(1).values,
                        size[:, 0], (size >= 1).sum(1)), -1)
    logits, errors = [], []
    for net, control in nets:
        base = net.mix(x)
        reps = [net.aggregate(raw), compress(total * net.units, net.encoder, "mean8"),
                aggregate(net, first), aggregate(net, selected)]
        z = [net.scorer(torch.cat((base, r), -1)).squeeze(-1) for r in reps]
        logits.append(torch.stack([*z, control(x, code)]))
        # Store sums over candidate positions per query. Handle event weights at reporting.
        per_arm = []
        for arm in range(1, len(z)):
            logit = (z[arm] - z[0]).abs()
            rep = torch.linalg.vector_norm(reps[arm] - reps[0], dim=-1)
            per_arm.append(torch.stack((logit.sum(1), rep.sum(1), (logit*large).sum(1),
                                        (rep*large).sum(1), (logit*rank_code_changed).sum(1)), 1))
        errors.append(torch.stack(per_arm, 1))
    return torch.stack(logits), torch.stack(errors), info


@torch.inference_mode()
def run(name: str, seeds: list[int], smoke: bool, fused: bool) -> None:
    started = time.monotonic()
    nets, mean, scale = models(name, seeds)
    data, paths = panel(name, "test", False)
    n = min(1024, len(data)) if smoke else len(data)
    mult = np.load(queries(name) / "test_mult.npy")[:n]
    block = 2048 if data.shape[1] == 101 else 8192
    root = OUT / name
    rr = np.empty((len(nets), len(ARMS), n), np.float64)
    errors = np.empty((len(nets), n, len(APPROX), 5), np.float32)
    counts = np.empty((n, 5), np.uint8)
    for i in range(0, n, block):
        sl = slice(i, min(i+block, n))
        x = normalize(data[sl].cuda(), mean, scale)
        raw = paths[sl].cuda()
        pred, err, meta = chunk(x, raw, nets, fused, i % (block*128) == 0)
        scores = pred.cpu().numpy()
        errors[:, sl] = err.cpu().numpy()
        counts[sl] = meta.cpu().numpy()
        for s, values in enumerate(scores):
            for j, z in enumerate(values):
                rr[s, j, sl] = (metrics(name, z, mult[sl]) if name in SIZES else
                                sequence_reciprocal(z, mult[sl]))
        if i % (block*128) == 0:
            print(name, seeds, sl.stop, n, round(time.monotonic()-started, 2), flush=True)
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite comparison")
    for s, seed in enumerate(seeds):
        for j, label in enumerate(("fixed", "swap")):
            old = ranks_file(name, label, seed, local=name in SIZES)
            np.testing.assert_array_equal(rr[s, j], np.load(old, mmap_mode="r")[:n])
        print(name, seed, dict(zip(ARMS, np.average(rr[s], axis=1, weights=mult))), flush=True)
        if not smoke:
            save(root / f"errors_{seed}.npy", errors[s])
            for j, label in enumerate(ARMS[2:], 2):
                save(root / f"{label}_{seed}.npy", rr[s, j])
    if not smoke and 0 in seeds:
        save(root / "counts.npy", counts)
    print("seconds", time.monotonic()-started, "peak GiB", torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=GRAPHS)
    parser.add_argument("seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fused", action="store_true")
    args = parser.parse_args()
    init_device()
    run(args.name, args.seeds, args.smoke, args.fused)
