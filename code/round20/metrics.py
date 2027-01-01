"""Author validation metrics averaged over batches, including the final short one."""
import torch
from torch import Tensor

CHUNK = 1 << 18


def _sum_batches(pairs: Tensor) -> Tensor:
    """Sum AP and ROC-AUC for equally sized batches of positive/negative pairs."""
    width = pairs.shape[1]
    pos = pairs[:, :, 0].contiguous().sort(dim=1).values
    neg = pairs[:, :, 1].contiguous().sort(dim=1).values
    # Every positive contributes precision at its threshold, including all ties.
    positives = width - torch.searchsorted(pos, pos)
    lower = torch.searchsorted(neg, pos)
    upper = torch.searchsorted(neg, pos, right=True)
    precision = positives.double() / (positives + width - lower)
    ap = precision.sum() / width
    # Count lower negatives as wins, tied negatives as half a win.
    auc = (lower + upper).sum(dtype=torch.float64) / (2 * width * width)
    return torch.stack((ap, auc))


@torch.no_grad()
def binary(scores: Tensor, batch: int) -> dict[str, float]:
    if (batch < 1 or scores.ndim != 2 or scores.shape[1] != 2 or not len(scores)
            or not scores.is_floating_point() or not torch.isfinite(scores).all()):
        raise ValueError("Expected finite (positive, negative) scores and a positive batch size")
    total = torch.zeros(2, dtype=torch.float64, device=scores.device)
    complete, tail = divmod(len(scores), batch)
    step = max(1, CHUNK // batch)
    for start in range(0, complete, step):
        stop = min(complete, start + step)
        total += _sum_batches(scores[start * batch:stop * batch].reshape(-1, batch, 2))
    if tail:
        total += _sum_batches(scores[-tail:].unsqueeze(0))
    ap, auc = (total / (complete + bool(tail))).tolist()
    return dict(ap=ap, auc=auc)
