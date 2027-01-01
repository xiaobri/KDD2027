"""Training events, negative sampling and strictly prior history cursors."""
from copy import copy
import json
from pathlib import Path

import torch
from torch import Tensor

from round19.data import Data as History, file_hash
from round20 import OUT

Batch = tuple[Tensor, Tensor, Tensor, Tensor]


class Files(History):
    def __init__(self, root: Path):
        self.root = root
        self.info = json.loads((root / "index.json").read_text())
        self.digest = file_hash(root / "index.json")


def lookup(hist: History, nodes: Tensor, t: Tensor) -> Tensor:
    """Parallel lower_bound per node. Rows may be arbitrarily permuted."""
    lo = hist.offset[nodes]
    hi = hist.offset[nodes + 1]
    for _ in range(hist.search_steps):
        mid = (lo + hi) >> 1
        right = (lo < hi) & (hist.when[mid.clamp_max(len(hist.when)-1)] < t)
        lo = torch.where(right, mid+1, lo)
        hi = torch.where(right, hi, mid)
    return lo


def forbidden(hist: History) -> Tensor:
    # The cursor equals the first CSR index of this (source,time) group.
    t = hist.when
    start = torch.ones_like(t, dtype=torch.bool)
    start[1:] = t[1:] != t[:-1]
    start[hist.offset[:-1].long().clamp_max(len(t)-1)] = True
    group = (torch.arange(len(t), device=t.device)*start).cummax(0).values
    return (group*len(hist.offset) + hist.neighbor).sort().values


def as_device(panel: Batch, device: str = 'cuda') -> Batch:
    return tuple(x.to(device, non_blocking=True) for x in panel)


def take(panel: Batch, start: int, stop: int) -> Batch:
    return tuple(x[start:stop] for x in panel)


def negatives(pool: Tensor, cursor: Tensor, generator: torch.Generator,
              blocked: Tensor | None, size: int) -> Tensor:
    def draw(n: int) -> Tensor:
        return pool[torch.randint(len(pool), (n,), generator=generator,
                                  device=pool.device, dtype=torch.int32)]
    dst = draw(len(cursor))
    if blocked is not None:
        ix = torch.arange(len(cursor), device=pool.device)
        for _ in range(100):
            keys = cursor[ix].long()*size + dst[ix]
            pos = torch.searchsorted(blocked, keys).clamp_max(len(blocked)-1)
            ix = ix[blocked[pos] == keys]
            if not len(ix):
                break
            dst[ix] = draw(len(ix))
        else:
            raise RuntimeError("Cannot sample a non-colliding destination")
    return dst


class Data:
    def __init__(self, name: str, cfg: dict):
        self.name, self.cfg = name, cfg
        root = OUT / name
        self.files = inputs = Files(root / 'inputs')
        self.full = History(name)
        self.hist = self.full
        if inputs.info["history_sha256"] != self.full.info["history_sha256"]:
            raise ValueError("History digest mismatch")
        panel = "dyg" if cfg["filtered"] else "train"
        if cfg["filtered"]:
            self.hist = copy(self.full)
            for k in ("offset", "neighbor", "when"):
                setattr(self.hist, k, inputs.get("dyg_" + k).cuda())
        self.hist.search_steps = int(torch.diff(self.hist.offset).max()).bit_length()
        self.blocked = forbidden(self.hist) if cfg['collision'] else None
        self.train = as_device(inputs.panel(panel))
        self.pool = inputs.get(panel + "_dst").cuda()
        self.val_files = Files(root / ("val_" + cfg['validation']))
        self.val = as_device(self.val_files.panel('val'))
        if len(self.val[0]) != inputs.info["val_end"]-inputs.info["train_end"]:
            raise ValueError("Validation coverage changed")
        self.digests = [file_hash(self.full.root / "index.json"), inputs.digest,
                        self.val_files.digest]

    def epoch(self) -> Batch:
        src, t, ids, end = self.train
        if self.cfg["shuffle"]:
            order = torch.randperm(len(src), generator=self.shuffle_rng, device=src.device,
                                   dtype=torch.int32)
            src, t, ids, end = (x[order] for x in self.train)
        dst = negatives(self.pool, end[:, 0], self.sampling_rng, self.blocked, len(self.hist.offset))
        neg_end = torch.empty_like(dst)
        for i in range(0, len(t), 1 << 22):
            ix = slice(i, i+(1 << 22))
            neg_end[ix] = lookup(self.hist, dst[ix], t[ix])
        return (src, t, torch.cat((ids, dst[:, None]), dim=1),
                torch.cat((end, neg_end[:, None]), dim=1))

    def seed(self, seed: int, state: list | None) -> None:
        self.shuffle_rng = torch.Generator(device='cuda').manual_seed(seed)
        self.sampling_rng = torch.Generator(device='cuda').manual_seed(
            0 if self.cfg["shuffle"] else seed)
        if state:
            self.shuffle_rng.set_state(state[0])
            self.sampling_rng.set_state(state[1])

    def state(self) -> list:
        return [self.shuffle_rng.get_state(), self.sampling_rng.get_state()]
