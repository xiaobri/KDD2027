"""Map cached exclusive history cursors to the upstream models' inputs."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from round19 import OUT

EPOCHS = 12


def file_hash(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def schedule(seed: int, rows: int, width: int) -> tuple[Tensor, Tensor]:
    # The first negative columns preferentially contain historical neighbors.
    # Choose a random permutation for each list, shared across all baselines.
    rng = np.random.default_rng(1900 + seed)
    cols = np.empty((rows, EPOCHS), np.int64)
    for i in range(0, rows, 8192):
        n = min(rows-i, 8192)
        x = rng.random((n, width-1))
        cols[i:i+n] = np.argsort(x, axis=1)[:, :EPOCHS] + 1
    shuffle = np.stack([rng.permutation(rows) for _ in range(EPOCHS)])
    return torch.from_numpy(cols), torch.from_numpy(shuffle)


class Data:
    def __init__(self, name: str, device: str = "cuda"):
        self.root = OUT / name / "inputs"
        self.info = json.loads((self.root / "index.json").read_text())
        if self.info["name"] != name:
            raise ValueError("Wrong graph")
        self.device = device
        self.offset, self.neighbor, self.when = [
            self.get(k).to(device) for k in ("offset", "neighbor", "when")]
        self.shift = 1 - self.info["dst_min"]
        self.vocab = self.info["dst_max"] + self.shift
        self.scale = self.info["units"]

    def get(self, key: str) -> Tensor:
        x = np.load(self.root / f"{key}.npy", mmap_mode="c")
        if sha256(memoryview(x)).hexdigest() != self.info["files"][key]:
            raise ValueError(f"Changed input {key}")
        return torch.from_numpy(x)

    def panel(self, name: str) -> tuple[Tensor, ...]:
        return tuple(self.get(name + "_" + k) for k in ("src", "time", "ids", "end"))

    def history(self, nodes: Tensor, ends: Tensor, size: int) -> tuple[Tensor, Tensor]:
        start = torch.maximum(self.offset[nodes], ends - size)
        ix = start[..., None] + torch.arange(size, device=nodes.device, dtype=torch.int32)
        valid = ix < ends[..., None]
        return torch.where(valid, ix, 0), valid

    def craft(self, src: Tensor, t: Tensor, ids: Tensor, ends: Tensor, length: int) -> tuple[Tensor, ...]:
        ix, valid = self.history(src, ends[:, 0], length)
        seq = torch.where(valid, self.neighbor[ix] + self.shift, 0)
        last = ends[:, 1:] - 1
        age = (t[:, None] - self.when[last.clamp_min(0)]).float() / self.scale
        return seq, ids + self.shift, torch.where(last >= self.offset[ids], age, -100000.)

    def dyg(self, src: Tensor, t: Tensor, ids: Tensor, ends: Tensor) -> tuple[Tensor, ...]:
        nodes = torch.cat((src[:, None], ids), 1)
        ix, valid = self.history(nodes, ends, 31)
        neighbor = torch.where(valid, self.neighbor[ix] + 1, 0)
        elapsed = (t[:, None, None] - self.when[ix]).float() / self.scale
        seq = torch.cat((nodes[..., None] + 1, neighbor), -1)
        ages = torch.cat((elapsed.new_zeros((*nodes.shape, 1)),
                          torch.where(valid, elapsed, 0.)), -1)
        return seq, ages

    def training(self, seed: int) -> tuple[tuple[Tensor, ...], Tensor]:
        src, time, ids, end = self.panel("train")
        cols, shuffle = schedule(seed, *ids.shape)
        dst = torch.cat((ids[:, :1], ids.gather(1, cols)), 1)
        cursors = torch.cat((end[:, :2], end.gather(1, cols + 1)), 1)
        return tuple(x.to(self.device) for x in (src, time, dst, cursors)), shuffle.to(self.device)


def sample(panel: tuple[Tensor, ...], rows: Tensor, epoch: Tensor) -> tuple[Tensor, ...]:
    src, time, dst, end = panel
    ids = torch.stack((dst[rows, 0], dst[rows, epoch+1]), 1)
    bound = torch.stack((end[rows, 0], end[rows, 1], end[rows, epoch+2]), 1)
    return src[rows], time[rows], ids, bound


def rank2(logits: Tensor) -> Tensor:
    pos, neg = logits[:, :1], logits[:, 1:]
    r = 2 + 2 * (neg > pos).sum(1) + (neg == pos).sum(1)
    # Invalid ranks fail the whole batch instead of silently winning as NaNs.
    return torch.where(logits.isfinite().all(1), r, 0).byte()
