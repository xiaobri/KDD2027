"""Run the upstream CRAFT and CRAFT-R scorers on precomputed strict histories."""
from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import sys
from types import ModuleType

import torch
from torch import Tensor, nn

from round19 import OUT

# Yi et al., NeurIPS 2025, Table 8 (Table 6 in arXiv:2505.19408).
FIELDS = ("length", "hidden_dropout", "attn_dropout", "emb_dropout", "layers", "batch", "dim")
SETTINGS = {
    "UCI":         (30, .3, .2, .2, 1, 200, 64),
    "Wikipedia":  (120, .1, .1, .2, 1, 200, 64),
    "Reddit":     (120, .1, .2, .1, 1, 200, 64),
    "Flights":     (90, .2, .2, .2, 1, 200, 64),
    "LastFM":     (120, .1, .1, .1, 1, 200, 64),
    "GoogleLocal": (60, .2, .1, .2, 2, 200, 128),
    "Flickr":      (90, .1, .1, .2, 1, 400, 128),
    "YouTube":     (90, .2, .2, .2, 2, 400, 128),
    "Taobao":      (60, .2, .1, .2, 2, 400, 128),
    "Yelp":        (60, .2, .2, .2, 2, 400, 128),
    "WikiLink":    (60, .2, .2, .2, 1, 400, 128),
    "review":     (120, .1, .2, .1, 1, 200, 128),
    "coin":        (60, .2, .2, .2, 1, 200, 128),
    "flight":      (90, .2, .2, .2, 1, 200, 128),
}

# luyi256/CRAFT at 81590a78dddf1f0f589bc710fec2effd83f6cd5a
HASHES = {
    "CRAFT": "fc26854a89ccbd58c2bef3699f58720c06e57b7df321d4a0d1691e0393b9e9d7",
    "modules": "e32885b8e923b65370756e762ae1c9e9962172634cad928ce304f0c0f82de0f0",
}


def config(name: str) -> dict:
    if name not in SETTINGS:
        raise ValueError(f"Unknown CRAFT graph {name}")
    return dict(zip(FIELDS, SETTINGS[name], strict=True))


def _load(name: str) -> ModuleType:
    path = OUT / "sources/CRAFT/models" / f"{name}.py"
    if sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected upstream CRAFT file {path}")
    spec = spec_from_file_location(f"_round19_craft_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def upstream() -> type[nn.Module]:
    # CRAFT imports models.modules by absolute name, also used by TGB-Seq.
    previous = sys.modules.get("models.modules")
    sys.modules["models.modules"] = _load("modules")
    try:
        return _load("CRAFT").CRAFT
    finally:
        if previous is None:
            del sys.modules["models.modules"]
        else:
            sys.modules["models.modules"] = previous


class Craft(nn.Module):
    """Both variants share the same per-graph schedule and positional encoding."""

    def __init__(self, name: str, repeat: bool, num_nodes: int, device: str = "cuda") -> None:
        super().__init__()
        settings = config(name)
        self.length = settings["length"]
        self.model = upstream()(
            n_layers=settings["layers"], n_heads=2, hidden_size=settings["dim"],
            hidden_dropout_prob=settings["hidden_dropout"],
            attn_dropout_prob=settings["attn_dropout"], emb_dropout_prob=settings["emb_dropout"],
            hidden_act="gelu", layer_norm_eps=1e-12, initializer_range=.02,
            n_nodes=num_nodes, max_seq_length=self.length, device=device, loss_type="BPR",
            use_pos=True, input_cat_time_intervals=False, output_cat_time_intervals=True,
            output_cat_repeat_times=repeat, num_output_layer=2, skip_connection=False,
        ).to(device)
        self.model.set_min_idx(1, 1)

    def forward(self, neighbors: Tensor, dst: Tensor, elapsed: Tensor) -> Tensor:
        """Score every destination in order, with zero padding only in neighbors."""
        if (dst.ndim != 2 or elapsed.shape != dst.shape
                or neighbors.shape != (len(dst), self.length)):
            raise ValueError("Mismatched CRAFT history and candidate shapes")
        # Only differences enter the official model. A per-query origin gives
        # nonnegative timestamps for seen nodes, preserving the missing sentinel.
        now = elapsed.amax(1).double().clamp_min_(0)
        last = (now[:, None] - elapsed.double()).masked_fill_(elapsed == -100000, -100000)
        lengths = torch.count_nonzero(neighbors, dim=1)
        logits = self.model(neighbors, lengths, None, now, test_dst=dst, dst_last_update_times=last)
        return logits.squeeze(-1)
