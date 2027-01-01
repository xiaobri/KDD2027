"""Post-hoc checks of event weighting and low-minus-high MRR interactions."""
import numpy as np

from round16.effects import write_csv
from round16.ppr import label
from round16.protocol import PUBLISHED
from round16.rank import MODES, SEEDS
from round18 import METHODS, OUT
from round18.report import DRAWS, GRAPHS, GROUPS, METRICS, NAMES, Totals, read, seed_fields

REFERENCES = ("ppr", "fixed", "counts", "matched")


def contrast(name: str, stats: Totals) -> tuple[np.ndarray, np.ndarray, int]:
    """Use the same block and seed draws for the low and high conditional effects."""
    ix = [GROUPS.index(b) - 1 for b in ("low", "high")]
    counts = stats.counts[ix]
    active = counts.sum(axis=0) > 0
    counts = counts[:, active]
    if counts.sum(axis=1).min() <= 0:
        raise ValueError("Both bands must be present")
    mass = stats.mass[ix][:, active, 0]
    delta = mass[:, :, -1:] - mass[:, :, [METHODS.index(m) for m in REFERENCES]]
    by_seed = delta.sum(axis=1) / counts.sum(axis=1)[:, None, None]
    graph = (*GRAPHS, *NAMES).index(name)
    rng = np.random.default_rng(717 + graph)
    n, b = len(SEEDS), counts.shape[1]
    seeds = np.random.default_rng(1717 + graph).integers(n, size=(DRAWS, n))
    draws = np.empty((len(REFERENCES), DRAWS))
    flat = np.ascontiguousarray(delta.transpose(0, 2, 3, 1)).reshape(-1, b)
    for start in range(0, DRAWS, 256):
        sl = slice(start, start + 256)
        fit = seeds[sl]
        i = np.arange(len(fit))[:, None]
        sample = rng.integers(b, size=(len(fit), b)) + i * b
        weights = np.bincount(sample.ravel(), minlength=len(fit)*b).reshape(-1, b).astype(float)
        size = counts @ weights.T
        if np.any(size == 0):
            raise ValueError("A bootstrap sample has no events in one band")
        total = (flat @ weights.T).reshape(2, len(REFERENCES), n, len(fit))
        averages = total[..., fit, i].mean(-1) / size[:, None, :]
        draws[:, sl] = averages[0] - averages[1]
    return by_seed[0] - by_seed[1], draws, b


def export() -> None:
    interactions, weighted = [], []
    for mode in MODES:
        data = {g: read(g, mode) for g in PUBLISHED}
        diff = {g: contrast(g, x) for g, x in data.items()}
        groups = {label(g): (g,) for g in data}
        groups.update(all14=tuple(data), without_taobao=tuple(g for g in data if g != "Taobao"))
        for title, members in groups.items():
            estimates = np.stack([diff[g][0] for g in members])
            mean = estimates.mean(0)
            samples = np.mean([diff[g][1] for g in members], axis=0)
            bounds = np.quantile(samples, [.025, .975], axis=1)
            for k, ref in enumerate(REFERENCES):
                interactions.append(dict(
                    graph=title, panel=mode, graphs=len(members), comparison=f"full-{ref}",
                    low_minus_high=mean[k].mean(), low=bounds[0, k], high=bounds[1, k],
                    graphs_up=int((estimates[:, k].mean(axis=1) > 0).sum()),
                    seed_pairs_up=int((estimates[:, k] > 0).sum()), **seed_fields(mean[k])))
            if len(members) == 1:
                continue
            for group in GROUPS:
                parts = [data[g].select(group) for g in members]
                events = sum(int(c.sum()) for c, _, _ in parts)
                mass = sum(m.sum(0) for _, m, _ in parts)
                for j, metric in enumerate(METRICS):
                    for i, method in enumerate(METHODS):
                        scores = mass[j, i] / events
                        weighted.append(dict(
                            graph=title, panel=mode, group=group, metric=metric, method=method,
                            events=events, mean=scores.mean(), **seed_fields(scores)))
    write_csv(OUT / "interactions.csv", interactions)
    write_csv(OUT / "event_weighted.csv", weighted)


if __name__ == "__main__":
    export()
