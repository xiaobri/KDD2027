"""Fit nested and capacity-matched corrections on the round 17 training tail."""
import argparse
from hashlib import sha256
import json
import time

import numpy as np
import torch
from torch import Tensor

from round8.run import SEEDS
from round10.run import init_device
from round15 import correction, counts
from round15.experiment import arrays, batch, save_json
from round16.ppr import label
from round16.protocol import PUBLISHED, digest
from round16.effects import write_csv
from round17.calibrate import verify_inputs
from round17.package import check_order, read_csv
from round17.train import checked_split, checkpoint, metadata, restore
from round18 import CACHE, METHODS, OUT

B, M, F, C = correction.CONTROL, correction.MARGIN, correction.ROUTES, counts.EXTRA
STATS = ("p_percentile", "q_percentile", "product")
S = STATS + tuple(x + "_x_direction" for x in STATS)
FIELDS = {
    "base": B, "margin": B + M, "flow": B + M + F, "counts": B + C,
    "no_flow": B + M + C, "no_margin": B + F + C, "matched": B + C + S,
    "full": B + M + F + C,
}
ALL_FIELDS = FIELDS["full"] + S
if tuple(FIELDS) != METHODS[3:] or FIELDS["full"] != counts.ARMS["flow_counts"]:
    raise RuntimeError("Changed field order")


def percentile(scores: Tensor) -> Tensor:
    """A candidate beats lower values and gets half credit against other ties."""
    ordered = scores.sort(dim=1).values
    x = scores.contiguous()
    left = torch.searchsorted(ordered, x)
    right = torch.searchsorted(ordered, x, right=True)
    return (left + right - 1).double() / (2 * (scores.shape[1] - 1))


def design(data: correction.Panel, history: Tensor) -> Tensor:
    if history.shape != (*data.raw.shape, 3) or not torch.isfinite(history).all() or history.min() < 0:
        raise ValueError("Invalid historical count columns")
    _, x = counts.augment(data, history)
    direction = x[..., B.index("direction"):B.index("direction") + 1]
    stats = torch.stack((percentile(data.raw), percentile(data.logits), data.p * data.q), -1)
    return torch.cat((x, stats, stats * direction), dim=-1)


def gaps(scores: np.ndarray) -> np.ndarray:
    if scores.ndim != 2 or scores.shape[1] < 2 or not np.isfinite(scores).all() or scores.min() < 0:
        raise ValueError("Invalid PPR panel")
    top = np.partition(scores, -2, axis=1)
    a, b = top[:, -1], top[:, -2]
    return np.divide(a - b, a, out=np.full(len(a), np.nan), where=a > 0)


def thresholds(scores: np.ndarray) -> dict:
    values = gaps(scores)
    low, high = np.nanquantile(values, [.25, .75])
    if not 0 <= low < high <= 1:
        raise ValueError("Calibration quantiles must be distinct")
    return dict(q25=float(low), q75=float(high), cal_zero=int(np.isnan(values).sum()))


def bins(values: np.ndarray, limits: dict) -> np.ndarray:
    return np.select([np.isnan(values), values <= limits["q25"], values >= limits["q75"]],
                     [3, 0, 2], default=1).astype(np.uint8)


def features(x: Tensor, method: str) -> Tensor:
    return x[..., [ALL_FIELDS.index(k) for k in FIELDS[method]]].contiguous()


def verify_solution(x: Tensor, offset: Tensor, model: dict) -> None:
    w = x.new_tensor(list(model["coef"].values()))
    z = offset + x @ w
    loss = -z.log_softmax(1)[:, 0].mean() + .5 * correction.RIDGE * w.dot(w)
    residual = z.softmax(1)
    residual[:, 0] -= 1
    grad = x.flatten(0, 1).T @ residual.flatten() / len(x) + correction.RIDGE * w
    np.testing.assert_allclose([loss.item(), grad.abs().max().item()],
                               [model["loss"], model["max_gradient"]], rtol=0, atol=1e-9)


@torch.inference_mode()
def fit_graph(name: str, device: str) -> None:
    start = time.monotonic()
    root, target = CACHE / name, OUT / name
    target.mkdir(parents=True, exist_ok=True)
    split = checked_split(root)
    verify_inputs(split, json.loads((root / "cal_flow.json").read_text()))
    references = {int(r["seed"]): r for r in read_csv(CACHE / "fits.csv") if r["graph"] == label(name)}
    flow = np.load(root / "cal_flow.npy", "r")
    if flow.shape != (split["cal_rows"], 101, 3):
        raise ValueError("Calibrator list mismatch")
    limits = thresholds(flow[:, :, 0])
    history = torch.from_numpy(np.load(root / "cal_counts.npy")).to(device)
    for seed in SEEDS:
        ref = references[seed]
        restore(metadata(name, seed, split), "cpu")
        ckpt = sha256(checkpoint(name, seed).read_bytes()).hexdigest()
        if ckpt != ref["checkpoint_sha256"]:
            raise ValueError("Checkpoint does not match round 17")
        for mode in ("original", "uniform"):
            check_order(root, name, seed, mode)
        tensors = arrays(root, "cal", seed)
        data = batch(tensors, slice(None), device)
        weight = correction.select_weight(data, False)
        if weight != float(ref["fixed"]):
            raise ValueError("Grid choice differs from round 17")
        offset = (correction.fixed_mixture(data, weight) + correction.EPS).log()
        x = design(data, history)
        models = {}
        for method, fields in FIELDS.items():
            inputs = features(x, method)
            model = correction.solve(inputs, offset, fields)
            verify_solution(inputs, offset, model)
            if method == "full":
                # Retain the exact published coefficients if the BLAS backend differs.
                original = json.loads((root / f"fit_{seed}.json").read_text())
                if original["split"] != split or original["fixed"] != weight:
                    raise ValueError("Changed reference split or weight")
                old = original["flow_counts"]
                if any(old["coef"][k] != float(ref[k]) for k in fields):
                    raise ValueError("Changed reference calibration")
                verify_solution(inputs, offset, old)
                np.testing.assert_allclose(model["loss"], old["loss"], rtol=0, atol=1e-8)
                model = dict(old, refit_loss=model["loss"], refit_max_coef_diff=max(
                    abs(model["coef"][k] - old["coef"][k]) for k in fields))
            models[method] = model
            del inputs
        save_json(target / f"fit_{seed}.json", dict(
            name=name, seed=seed, fixed=weight, models=models, split=split, limits=limits,
            checkpoint_sha256=ckpt, cal_sha256=[digest(v) for v in tensors],
            history_sha256=digest(np.load(root / "cal_counts.npy", "r")), ridge=correction.RIDGE))
        del x, data, offset
        print(name, seed, "models", len(models), "max_gradient",
              max(m["max_gradient"] for m in models.values()), "refit_diff",
              models["full"]["refit_max_coef_diff"], "elapsed", round(time.monotonic() - start, 2),
              flush=True)


def read_fit(name: str, seed: int) -> dict:
    record = json.loads((OUT / name / f"fit_{seed}.json").read_text())
    if (record["name"] != name or record["seed"] != seed or record["ridge"] != correction.RIDGE
            or record["fixed"] not in correction.GRID or tuple(record["models"]) != tuple(FIELDS)
            or record["split"] != json.loads((CACHE / name / "split.json").read_text())):
        raise ValueError("Fit metadata mismatch")
    for method, fields in FIELDS.items():
        if tuple(record["models"][method]["coef"]) != fields:
            raise ValueError(f"Wrong feature mask for {name}/{seed}/{method}")
    return record


@torch.inference_mode()
def export() -> None:
    fits, splits = [], []
    for name in PUBLISHED:
        root = CACHE / name
        for seed in SEEDS:
            rec = read_fit(name, seed)
            tensors = arrays(root, "cal", seed)
            history = np.load(root / "cal_counts.npy")
            if ([digest(v) for v in tensors] != rec["cal_sha256"]
                    or digest(history) != rec["history_sha256"]
                    or rec["limits"] != thresholds(tensors[0][:, :, 0])):
                raise ValueError("Changed calibration panel")
            data = batch(tensors, slice(None), "cpu")
            if rec["fixed"] != correction.select_weight(data, False):
                raise ValueError("Weight differs on CPU")
            offset = (correction.fixed_mixture(data, rec["fixed"]) + correction.EPS).log()
            x = design(data, torch.from_numpy(history))
            for method, model in rec["models"].items():
                verify_solution(features(x, method), offset, model)
                fits.append(dict(graph=label(name), seed=seed, method=method, fixed=rec["fixed"],
                                 parameters=len(model["coef"]), ridge=rec["ridge"],
                                 checkpoint_sha256=rec["checkpoint_sha256"],
                                 loss=model["loss"], iterations=model["iterations"],
                                 max_gradient=model["max_gradient"],
                                 refit_loss=model.get("refit_loss", ""),
                                 refit_max_coef_diff=model.get("refit_max_coef_diff", ""),
                                 **{k: model["coef"].get(k, "") for k in ALL_FIELDS}))
            del x, data
        splits.append(dict(graph=label(name), **rec["limits"], **rec["split"]))
        print("CPU verified", name, flush=True)
    write_csv(OUT / "fits.csv", fits)
    write_csv(OUT / "splits.csv", splits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*", metavar="GRAPH")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if not set(args.graphs).issubset(PUBLISHED) or not (args.graphs or args.export):
        parser.error("Provide graphs or --export")
    if args.graphs and args.device == "cuda":
        if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 6 * 2**30:
            raise RuntimeError("Expose one GPU with at least 6 GiB free for calibration")
        init_device()
    for graph in args.graphs:
        fit_graph(graph, args.device)
    if args.export:
        export()
