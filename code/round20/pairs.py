"""Dynamic padding by logical batch. Microbatches never change the widths."""

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from round19.data import Data as History, rank2
from round20.data import Batch, take
from round20.metrics import binary


def widths(hist: History, panel: Batch, cfg: dict, joint: bool) -> Tensor:
    """Batch maxima of source, positive and negative history lengths, including self."""
    src, _, ids, end = panel
    length, patch = (cfg["model"][k] for k in ("length", "patch"))
    batch = cfg["batch"]
    result = []
    stride = batch*1024
    for start in range(0, len(src), stride):
        ix = slice(start, start+stride)
        source = end[ix, 0] - hist.offset[src[ix]]
        targets = end[ix, 1:] - hist.offset[ids[ix]]
        other = targets[:, 1:].amax(1)
        sizes = torch.stack((source, targets[:, 0], other), 1)
        if len(sizes) % batch:
            sizes = F.pad(sizes, (0, 0, 0, (-len(sizes)) % batch))
        result.append(sizes.reshape(-1, batch, 3).amax(1))
    sizes = torch.cat(result)
    sizes = (sizes // patch * patch + patch).clamp_max_(length)
    left, pos, neg = sizes.unbind(1)
    if joint:
        pos = neg = torch.maximum(pos, neg)
    if cfg['shared_width']:
        pos, neg = torch.maximum(left, pos), torch.maximum(left, neg)
        return torch.stack((pos, pos, neg, neg), 1)
    return torch.stack((left, pos, left, neg), 1)


def plans_for(hist: History, panel: Batch, cfg: dict) -> list[tuple]:
    return list(map(tuple, widths(hist, panel, cfg, False).tolist()))


def inputs(hist: History, src: Tensor, t: Tensor, dst: Tensor, first: Tensor,
           last: Tensor, size: int) -> tuple[Tensor, Tensor]:
    nodes = torch.stack((src, dst), -1)
    end = torch.stack((first, last), -1)
    ix, valid = hist.history(nodes, end, size-1)
    seq = torch.cat((nodes[..., None]+1, torch.where(valid, hist.neighbor[ix]+1, 0)), -1)
    age = (t[:, None, None] - hist.when[ix]).float()/hist.scale
    elapsed = F.pad(torch.where(valid, age, 0.), (1, 0))
    return seq, elapsed


def score(model: torch.nn.Module, hist: History, panel: Batch, width: tuple) -> Tensor:
    src, t, ids, end = panel
    k = ids.size(1)
    args = inputs(hist, src.repeat_interleave(k), t.repeat_interleave(k), ids.flatten(),
                  end[:, 0].repeat_interleave(k), end[:, 1:].flatten(), max(width))
    return model(*args, widths=width).view(len(src), k)


def pairs(model: torch.nn.Module, hist: History, panel: Batch, shape: tuple, cfg: dict) -> Tensor:
    if shape[:2] == shape[2:]:
        return score(model, hist, panel, shape[:2])
    src, t, ids, end = panel
    pos = score(model, hist, (src, t, ids[:, :1], end[:, :2]), shape[:2])
    neg = score(model, hist, (src, t, ids[:, 1:], end[:, ::2]), shape[2:])
    return torch.cat((pos, neg), 1)


def slate(model: torch.nn.Module, hist: History, panel: Batch, cfg: dict,
          joint: bool) -> Tensor:
    """In validation, upstream uses separate positive and negative calls.
    In testing, all candidates of a list receive the same batch context.
    """
    plans = widths(hist, panel, cfg, joint).tolist()
    batch = cfg["batch"]
    scores = torch.empty_like(panel[2], dtype=torch.float32)
    k = scores.size(1)
    capacity = 1024 if model.length > 100 else 2048
    for i, plan in enumerate(plans):
        pos, neg = tuple(plan[:2]), tuple(plan[2:])
        start, stop = batch*i, min(len(scores), batch*(i+1))
        if pos == neg:
            step = max(1, capacity//k)
            for j in range(start, stop, step):
                b = min(j+step, stop)
                scores[j:b] = score(model, hist, take(panel, j, b), pos)
        else:
            src, t, ids, end = take(panel, start, stop)
            scores[start:stop, :1] = score(model, hist, (src, t, ids[:, :1], end[:, :2]), pos)
            sub = (src, t, ids[:, 1:], torch.cat((end[:, :1], end[:, 2:]), 1))
            step = max(1, capacity//(k-1))
            for j in range(0, stop-start, step):
                b = min(j+step, stop-start)
                scores[start+j:start+b, 1:] = score(model, hist, take(sub, j, b), neg)
    return scores


def validation(model: torch.nn.Module, hist: History, panel: Batch, cfg: dict) -> dict:
    if cfg['criterion'] == 'mrr':
        return dict(mrr=tgb_mrr(model, hist, panel, cfg))
    raw = slate(model, hist, panel, cfg, False)
    if not bool(raw.isfinite().all()):
        raise ValueError("Invalid validation logits")
    return binary(raw.sigmoid(), cfg["batch"])


def tgb_mrr(model: torch.nn.Module, hist: History, panel: Batch, cfg: dict) -> float:
    # Official TGB evaluator averages over events. Use midranks on probabilities.
    parts = []
    step = cfg["batch"]*128
    for i in range(0, len(panel[0]), step):
        scores = slate(model, hist, take(panel, i, i+step), cfg, False)
        ranks = rank2(scores.sigmoid())
        if not bool(scores.isfinite().all()) or int(ranks.min()) == 0:
            raise ValueError("Invalid validation logits")
        parts.append((2./ranks.double()).sum())
    return float(torch.stack(parts).sum()) / len(panel[0])


def test_ranks(model: torch.nn.Module, hist: History, panel: Batch, cfg: dict) -> np.ndarray:
    values = []
    step = cfg['batch']*128
    for i in range(0, len(panel[0]), step):
        part = tuple(x.cuda(non_blocking=True) for x in take(panel, i, i+step))
        scores = slate(model, hist, part, cfg, True)
        values.append(rank2(scores).cpu())
    return torch.cat(values).numpy()
