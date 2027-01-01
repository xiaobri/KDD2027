"""Replay frozen test scores in float64 and verify all shared ranks before export."""
import argparse
import json
import time

import numpy as np
from scipy.stats import rankdata
import torch
from torch import Tensor

from round8.run import SEEDS
from round10.run import init_device
from round15 import correction, counts
from round15.experiment import save_json
from round16.effects import write_csv
from round16.ppr import label
from round16.protocol import PUBLISHED, SEED, digest, load
from round16.rank import MODES
from round17 import PREVIOUS
from round17.predict import counts_file
from round17.rank import select
from round18 import BANDS, CACHE, METHODS, OUT
from round18.fit import ALL_FIELDS, FIELDS, bins, design, gaps, read_fit


def coefficients(fit: dict, device: str) -> Tensor:
    w = torch.zeros((len(ALL_FIELDS), len(FIELDS)), dtype=torch.float64)
    for j, (method, fields) in enumerate(FIELDS.items()):
        values = fit["models"][method]["coef"]
        if set(values) != set(fields):
            raise ValueError("Incorrect design for " + method)
        for k in fields:
            w[ALL_FIELDS.index(k), j] = values[k]
    if not torch.isfinite(w).all():
        raise ValueError("Nonfinite coefficient")
    return w.to(device)


def rank2(flow: Tensor, logits: Tensor, age: Tensor, history: Tensor,
          weight: float, coef: Tensor) -> Tensor:
    data = correction.panel(flow, logits, age)
    fixed = correction.fixed_mixture(data, weight)
    x = design(data, history)
    corrected = (fixed + correction.EPS).log().unsqueeze(-1) + x @ coef
    raw = torch.stack((data.raw, data.logits, fixed), -1)
    scores = torch.cat((raw, corrected), -1)
    if not torch.isfinite(scores).all():
        raise ValueError("Invalid test scores")
    pos, neg = scores[:, :1], scores[:, 1:]
    return (2 + 2 * (neg > pos).sum(1) + (neg == pos).sum(1)).byte()


def check_sample(flow: np.ndarray, age: np.ndarray, history: np.ndarray, logits: np.ndarray,
                 fit: dict, ranks: np.ndarray) -> None:
    """Independent midranks and one CPU dot product per reduced feature matrix."""
    data = correction.panel(*map(torch.from_numpy, (flow, logits, age)))
    fixed = correction.fixed_mixture(data, fit["fixed"])
    _, x = counts.augment(data, torch.from_numpy(history))
    p, q = data.p.numpy(), data.q.numpy()
    pct = [(rankdata(z, axis=1) - 1) / (z.shape[1] - 1) for z in (flow[:, :, 0], logits)]
    stats = np.stack((*pct, p * q), axis=-1)
    direction = np.divide(q - p, q + p, out=np.zeros_like(q), where=(p + q) > 0)
    columns = np.concatenate((x.numpy(), stats, stats * direction[..., None]), axis=-1)
    scores = [data.raw.numpy(), logits, fixed.numpy()]
    for method, fields in FIELDS.items():
        w = fit["models"][method]["coef"]
        # BLAS GEMV may reduce its final row differently and break an exact tie.
        correction_score = np.zeros_like(p)
        for k in fields:
            correction_score += columns[..., ALL_FIELDS.index(k)] * w[k]
        scores.append(np.log(fixed.numpy() + correction.EPS) + correction_score)
    expected = np.stack([2 * rankdata(-x, axis=1)[:, 0] for x in scores], -1)
    np.testing.assert_array_equal(expected, ranks)


def check_panel(name: str) -> tuple[int, int, np.ndarray]:
    events, rows, old, mult = load(name)
    previous = PREVIOUS / name
    uniform = np.load(previous / "uniform_ids.npy", "r")
    meta = json.loads((previous / "uniform.json").read_text())
    if (uniform.shape != (len(rows), 101) or uniform.dtype != np.int32
            or not np.array_equal(uniform[:, 0], old[:, 0])
            or meta != dict(name=name, seed=SEED, negatives=100, events=int(mult.sum()),
                            queries=len(rows), history=digest(events), rows=digest(rows),
                            original=digest(old), ids=digest(uniform))):
        raise ValueError(f"Inconsistent test inputs for {name}")
    return len(rows), old.shape[1], mult


@torch.inference_mode()
def run(name: str, modes: tuple[str, ...], device: str, batch_size: int) -> None:
    start = time.monotonic()
    root, cache, prev = OUT / name, CACHE / name, PREVIOUS / name
    fits = [read_fit(name, s) for s in SEEDS]
    params = [coefficients(fit, device) for fit in fits]
    limits = fits[0]["limits"]
    if any(f["limits"] != limits for f in fits):
        raise ValueError("Inconsistent confidence thresholds")
    n, width, mult = check_panel(name)
    flow = np.load(prev / "test_flow.npy", "r")
    age = np.load(prev / "age.npy", "r")
    if flow.shape != (n, width + 100, 3) or age.shape != flow.shape[:2]:
        raise ValueError("Invalid diffusion layout")
    print(name, n, "lists, fingerprints verified", round(time.monotonic()-start, 1), flush=True)
    for mode in modes:
        history = np.load(counts_file(name, mode), "c")
        logits = [np.load(cache / f"{mode}_logits_{s}.npy", "c") for s in SEEDS]
        ref = np.load(cache / f"{mode}_rank2.npy", "r")
        shape = n, width if mode == "original" else 101
        if (history.shape != (*shape, 3) or any(z.shape != shape for z in logits)
                or ref.shape != (n, len(SEEDS), 4)):
            raise ValueError("Invalid test shapes")
        tmp = root / f"{mode}_rank2.tmp.npy"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                       shape=(n, len(SEEDS), len(METHODS)))
        groups = np.empty(n, np.uint8)
        ties = 0
        for i in range(0, n, batch_size):
            sl = slice(i, min(n, i + batch_size))
            f, a = select(flow[sl], mode, width), select(age[sl], mode, width)
            gap = gaps(f[:, :, 0])
            groups[sl] = bins(gap, limits)
            ties += int(mult[sl][gap == 0].sum())
            ft, at, ht = [torch.from_numpy(x).to(device) for x in (f, a, history[sl])]
            for s in SEEDS:
                z = torch.from_numpy(logits[s][sl]).to(device)
                out[sl, s] = rank2(ft, z, at, ht, fits[s]["fixed"], params[s]).cpu().numpy()
            np.testing.assert_array_equal(out[sl][:, :, [0, 1, 2, 10]], ref[sl])
            if sl.stop // 250000 > i // 250000:
                print(name, mode, sl.stop, "/", n, round(time.monotonic()-start, 1), flush=True)
        ix = np.linspace(0, n-1, min(n, 256), dtype=int)
        for s in SEEDS:
            check_sample(select(flow[ix], mode, width), select(age[ix], mode, width),
                         history[ix], logits[s][ix], fits[s], out[ix, s])
        out.flush()
        del out
        group_tmp = root / f"{mode}_group.tmp.npy"
        np.save(group_tmp, groups)
        group_tmp.replace(root / f"{mode}_group.npy")
        tmp.replace(root / f"{mode}_rank2.npy")
        info = dict(graph=label(name), panel=mode, events=int(mult.sum()), lists=n,
                    neg=shape[1] - 1, checked_ranks=len(ix) * len(SEEDS) * len(METHODS),
                    shared_ranks=n * len(SEEDS) * 4, nonzero_top_ties=ties, **limits,
                    **{key: int(mult[groups == j].sum()) for j, key in enumerate(BANDS)})
        save_json(root / f"{mode}_checks.json", info)
        print(name, mode, "verified", info, round(time.monotonic()-start, 1), flush=True)


def export() -> None:
    checks = [json.loads((OUT / g / f"{mode}_checks.json").read_text())
              for g in PUBLISHED for mode in MODES]
    for info in checks:
        if sum(info[k] for k in BANDS) != info["events"]:
            raise ValueError("Band totals differ")
    write_csv(OUT / "checks.csv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*", metavar="GRAPH")
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if (not set(args.graphs).issubset(PUBLISHED) or not (args.graphs or args.export)
            or args.batch < 1):
        parser.error("Provide valid graphs or --export and a positive batch size")
    if args.graphs and args.device == "cuda":
        init_device()
    for graph in args.graphs:
        run(graph, MODES if args.mode == "both" else (args.mode,), args.device, args.batch)
    if args.export:
        export()
