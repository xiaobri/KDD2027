"""Schedules from the pinned authors' repositories, before examining scores."""
from round19.craft import config as craft_config

SMALL = {"Wikipedia", "Reddit", "LastFM", "UCI", "Flights"}
TGB = {"flight", "coin", "review"}
METHODS = ("craft", "craft_r", "dygformer")
LR = 1e-4


def settings(name: str, method: str) -> dict:
    cfg = craft_config(name)
    if method not in METHODS:
        raise ValueError(method)
    if method == 'dygformer':
        from round20.dygformer import config
        seq = name not in SMALL | TGB
        return dict(model=config(name), batch=cfg["batch"], epochs=50 if seq else 100,
                    patience=5 if seq else 20, criterion="mrr" if name in TGB else "ap_auc",
                    shuffle=False, filtered=name in SMALL, collision=False, shared_width=seq,
                    validation="tgb" if name in TGB else method, lr=LR)
    return dict(model=cfg, batch=cfg['batch'], epochs=200, patience=15, criterion="ap",
                shuffle=True, filtered=False, collision=name in SMALL,
                validation="craft", lr=LR)


def improved(criterion: str, current: dict, best: dict | None) -> bool:
    if best is None:
        return True
    if criterion == 'ap':
        return current['ap'] > best['ap']
    if criterion == 'mrr':
        return current['mrr'] >= best['mrr']
    if criterion == 'ap_auc':
        return all(current[k] >= best[k] for k in ('ap', 'auc'))
    raise ValueError(criterion)
