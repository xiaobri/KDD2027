"""Count-only control. Keep the network dimensions and optimization budget of Wide."""
import argparse
from pathlib import Path

import torch
from torch import Tensor

from round5.data import ROOT
from round8.run import SEEDS, statistics
from round9.model import PathRanker
from round10.run import init_device
from round11.train import optimize, schedule
from round13.train import GRAPHS, panel

OUT = ROOT / "runs/round14"


def count_code(raw: Tensor) -> Tensor:
    """Injective function of the number of records only, including the all-zero row."""
    if raw.shape[-2:] != (8, 16) or raw.dtype != torch.uint8:
        raise ValueError("Expected eight byte records per candidate")
    n = (raw[..., 0] != 0).sum(-1, keepdim=True)
    grid = torch.arange(1, 9, device=raw.device)
    return torch.cat((n >= grid, n == grid), -1).byte()


class CountRanker(PathRanker):
    def __init__(self, method: str = "count") -> None:
        if method != "count":
            raise ValueError(method)
        super().__init__("pooled")

    def aggregate(self, raw: Tensor) -> Tensor:
        code = raw.float()
        return code + self.encoder(code)


def metadata(name: str, seed: int, smoke: bool) -> dict:
    if name not in GRAPHS or seed not in SEEDS:
        raise ValueError((name, seed))
    meta = schedule("single", name, "count", seed, smoke, (name,))
    return dict(meta, version=14, code="threshold_onehot")


def checkpoint(meta: dict) -> Path:
    tag = "smoke_" if meta["smoke"] else ""
    return OUT / meta["target"] / f"{tag}count_{meta['seed']}.pt"


def load(name: str, seed: int, smoke: bool, device: str) -> tuple[CountRanker, Tensor, Tensor]:
    meta = metadata(name, seed, smoke)
    data = torch.load(checkpoint(meta), map_location=device, weights_only=True)
    if data["meta"] != meta or data["steps"] != (meta["decay_after"], meta["updates"]):
        raise ValueError("Unexpected count model or schedule")
    net = CountRanker().to(device)
    net.load_state_dict(data["model"])
    if not all(p.isfinite().all() for p in net.parameters()):
        raise ValueError("Nonfinite weights")
    return net.eval(), data["mean"], data["scale"]


def fit(name: str, smoke: bool) -> None:
    pending = []
    for seed in ((0,) if smoke else SEEDS):
        meta = metadata(name, seed, smoke)
        if checkpoint(meta).exists():
            load(name, seed, smoke, "cpu")
        else:
            pending.append(meta)
    if not pending:
        return
    x, raw = panel(name, "train", smoke)
    graph = x.cuda()
    mean, scale = statistics([graph])
    codes = torch.cat([count_code(block.cuda()) for block in raw.split(8192)])
    for meta in pending:
        model, steps = optimize(meta, [graph], [codes], mean, scale, factory=CountRanker)
        dst = checkpoint(meta)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.pt")
        torch.save(dict(model=model.state_dict(), steps=steps, meta=meta,
                        mean=mean, scale=scale), tmp)
        tmp.replace(dst)
        print(name, dst.name, steps, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=GRAPHS)
    args = parser.parse_args()
    init_device()
    for target in args.names:
        fit(target, True)
        fit(target, False)
