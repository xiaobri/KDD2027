"""Keep one historical path verbatim and pool the other seven without retraining."""
from typing import NamedTuple

import torch
from torch import Tensor

from round9.model import PathRanker

# 480 times the original inverse divisors. The constant validity column cancels.
METRIC = (0, 20, 20, 3, 5, 5, 20, 3, 20, 3, 20, 3, 20, 3, 10, 3)


class Cache(NamedTuple):
    kept: Tensor
    sums: Tensor


def pack(raw: Tensor, recent: bool = False) -> Cache:
    """Input follows the replay contract: newest first, valid prefix, zero padded."""
    if raw.shape[-2:] != (8, 16) or raw.dtype != torch.uint8:
        raise ValueError("Expected eight 16-byte records")
    values = raw.int()
    total = values.sum(-2, keepdim=True, dtype=torch.int32)
    if recent:
        kept = raw[..., 0, :].contiguous()
    else:
        valid = raw[..., 0] != 0
        count = valid.sum(-1, keepdim=True, dtype=torch.int32)
        metric = torch.tensor(METRIC, dtype=torch.int32, device=raw.device)
        centered = (values * count.unsqueeze(-1) - total) * metric
        # Each square is < 2^31. Accumulate 16 squares in int64.
        distances = (centered * centered).sum(-1, dtype=torch.int64)
        idx = distances.masked_fill_(~valid, -1).argmax(-1, keepdim=True)
        kept = raw.gather(-2, idx.unsqueeze(-1).expand(*idx.shape, 16)).squeeze(-2)
    return Cache(kept, (total.squeeze(-2) - kept).half())


def representatives(cache: Cache, units: Tensor) -> tuple[Tensor, Tensor]:
    """Return scaled singleton and centroid, and the mass of the latter."""
    first = cache.kept.float() * units
    rest = cache.sums.float() * units
    mass = rest[..., :1].round()
    return torch.stack((first, rest / mass.clamp_min(1)), -2), mass


def aggregate(net: PathRanker, cache: Cache) -> Tensor:
    points, mass = representatives(cache, net.units)
    messages = net.encoder(points)
    residual = (cache.kept.float() + cache.sums.float()) * net.units
    return residual + (messages[..., 0, :] + mass * messages[..., 1, :])


def score(net: PathRanker, x: Tensor, cache: Cache) -> Tensor:
    return net.scorer(torch.cat((net.mix(x), aggregate(net, cache)), -1)).squeeze(-1)


def projected_pack(raw: Tensor, net: PathRanker) -> Cache:
    """Measure distances after W1 but keep the original bytes in the cache."""
    if raw.dtype != torch.uint8 or raw.shape[-2:] != (8, 16):
        raise ValueError("Expected eight 16-byte records")
    values = raw.float()
    total = values.sum(-2, keepdim=True)
    n = (total[..., :1] / 255).round()
    # Center in integer coordinates before projection. The factor n does not
    # change the maximizer. Forming the difference first keeps two-way ties.
    centered = (values * n - total) * net.units
    proj = net.encoder[0](centered)
    distances = (proj * proj).sum(-1)
    distances.masked_fill_(raw[..., 0] == 0, -1)
    idx = distances.argmax(-1, keepdim=True)
    kept = raw.gather(-2, idx.unsqueeze(-1).expand(*idx.shape, 16)).squeeze(-2)
    return Cache(kept, (total.squeeze(-2) - kept).half())
