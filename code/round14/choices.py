"""Enumerate singleton choices for the conditional, post-hoc error analysis."""
import argparse
import json
import time

import numpy as np
import torch
from torch import Tensor

from round5.run import normalize
from round7.data import folder as queries
from round8.run import SEEDS
from round9.model import PathRanker
from round10.run import init_device
from round13.train import GRAPHS, panel
from round14.count import OUT
from round14.evaluate import models
from round14.model import Cache, aggregate


def choice_errors(net: PathRanker, base: Tensor, raw: Tensor) -> Tensor:
    """Return the Recent error, uniform expectation and minimum at each position."""
    # Keep the original matrix shapes. Compacting candidates or stacking the
    # alternatives into one batch can switch TF32 kernels on the same device.
    full = net.scorer(torch.cat((base, net.aggregate(raw)), -1)).squeeze(-1)
    total = raw.float().sum(-2)
    valid = raw[..., 0] != 0
    errors = []
    for j in range(raw.shape[-2]):
        kept = raw[..., j, :].contiguous()
        cache = Cache(kept, (total - kept.float()).half())
        values = torch.cat((base, aggregate(net, cache)), -1)
        errors.append((net.scorer(values).squeeze(-1) - full).abs())
    gaps = torch.stack(errors, -1)
    expected = gaps.masked_fill(~valid, 0).sum(-1) / valid.sum(-1).clamp_min(1)
    best = gaps.masked_fill(~valid, torch.inf).amin(-1)
    return torch.stack((gaps[..., 0], expected, best), -1).masked_fill(~valid[..., :1], 0)


@torch.inference_mode()
def run(name: str, smoke: bool = False) -> None:
    start = time.monotonic()
    nets, mu, sd = models(name, list(SEEDS))
    data, paths = panel(name, "test", False)
    n = min(1024, len(data)) if smoke else len(data)
    step = 2048 if data.shape[1] == 101 else 8192
    weights = torch.from_numpy(np.load(queries(name) / "test_mult.npy")[:n].astype(np.float64)).cuda()
    totals = torch.zeros(len(nets), 3, dtype=torch.float64, device="cuda")
    count = torch.zeros((), dtype=torch.float64, device="cuda")
    for i in range(0, n, step):
        sl = slice(i, min(i + step, n))
        raw = paths[sl].cuda()
        x = normalize(data[sl].cuda(), mu, sd)
        w = weights[sl, None] * (raw[..., 2, 0] != 0)
        count += w.sum()
        for s, (net, _) in enumerate(nets):
            error = choice_errors(net, net.mix(x), raw)
            totals[s] += (error * w[..., None]).sum((0, 1))
        if i % (step * 64) == 0:
            print(name, i, n, round(time.monotonic() - start, 2), flush=True)
    if not count.item() and smoke:
        return
    values = (totals / count).cpu().numpy()
    if not np.isfinite(values).all() or (values[:, 2:] > values[:, :2] + 1e-7).any():
        raise ValueError("Bad per-choice logit errors")
    out = {"positions": int(count.item()), "seeds": list(SEEDS)}
    for key, array in zip(("recent", "uniform", "minimum"), values.T, strict=True):
        out[key] = dict(mean=float(array.mean()), seeds=array.tolist())
    print(name, out, round(time.monotonic() - start, 2), flush=True)
    if not smoke:
        folder = OUT / name
        report = json.loads((folder / "report.json").read_text())
        if out["positions"] != report["multirecord"]:
            raise ValueError("Candidate multiplicity mismatch")
        np.testing.assert_allclose(values[:, 0], report["mae3"]["values"]["recent"]["seeds"],
                                   atol=1e-9, rtol=1e-7)
        tmp = folder / "choices.tmp"
        tmp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        tmp.replace(folder / "choices.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=GRAPHS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    init_device()
    for graph in args.graphs:
        run(graph, args.smoke)
