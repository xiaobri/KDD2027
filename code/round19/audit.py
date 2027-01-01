"""Verify the fit protocol, checkpoints and a CPU replay of evenly spaced test lists."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch

from round16.effects import write_csv
from round16.ppr import label
from round16.protocol import load
from round19 import OUT, PREVIOUS, SOURCES
from round19.craft import Craft, SETTINGS
from round19.data import Data, EPOCHS, file_hash
from round19.dygformer import DyGFormer
from round19.report import BASELINES, MODES, SEEDS


def model_for(name: str, method: str, state: dict, vocab: int) -> torch.nn.Module:
    if method == "dygformer":
        model = DyGFormer()
    else:
        # Do not initialize millions of learned node vectors just to overwrite them.
        with torch.device("meta"):
            model = Craft(name, method == "craft_r", vocab, device="meta")
        model.model.device = "cpu"
    model.load_state_dict(state, assign=True, strict=True)
    return model.eval()


def verified_inputs(data: Data, mode: str, events: np.ndarray, rows: np.ndarray,
                    count: int) -> tuple[torch.Tensor, ...]:
    src, time, ids, ends = data.panel(mode)
    take = np.linspace(0, len(src)-1, count, dtype=int)
    selected = src[take], time[take], ids[take], ends[take]
    u, t, candidates, cursor = (x.numpy() for x in selected)
    np.testing.assert_array_equal(u, events[rows[take], 0])
    np.testing.assert_array_equal(t, events[rows[take], 2])
    np.testing.assert_array_equal(candidates[:, 0], events[rows[take], 1])
    # Independent binary searches. Match each cursor against the strictly
    # earlier prefix of the undirected chronological adjacency list.
    offset, clock = data.offset.numpy(), data.when.numpy()
    nodes = np.column_stack((u, candidates))
    for i, j in np.ndindex(cursor.shape):
        v = nodes[i, j]
        start, stop = offset[v:v+2]
        if cursor[i, j] != start + np.searchsorted(clock[start:stop], t[i]):
            raise ValueError("Inconsistent strict-history cursor")
    return selected


@torch.inference_mode()
def check(name: str, n: int = 64) -> tuple[list[dict], list[dict], list[dict]]:
    data = Data(name, "cpu")
    split = data.info["split"]
    if split != json.loads((PREVIOUS / name / "split.json").read_text()):
        raise ValueError("Changed split")
    events, rows, _, _ = load(name)
    panels = {mode: verified_inputs(data, mode, events, rows, n) for mode in MODES}
    scores, training, history = [], [], []
    for method in BASELINES:
        folder = OUT / name / method
        upstream = SOURCES["DyGLib" if method == "dygformer" else "CRAFT"]
        for seed in SEEDS:
            record = json.loads((folder / f"done_{seed}.json").read_text())
            path = folder / f"best_{seed}.pt"
            metrics = record["metrics"]
            best = max(metrics, key=lambda m: m["cal_mrr"])
            if (record["smoke"] or (name, method, seed) != (record["name"], record["method"],
                                                            record["seed"])
                    or record["index_sha256"] != file_hash(data.root / "index.json")
                    or record["checkpoint_sha256"] != file_hash(path)
                    or record["upstream"] != upstream or record["epochs"] != EPOCHS
                    or record["batch"] * 256 != split["train_rows"]
                    or [(s["epoch"], s["steps"]) for s in metrics] != [
                        (i + 1, 256) for i in range(EPOCHS)]
                    or record["best_epoch"] != best["epoch"] or record["best_cal"] != best["cal_mrr"]):
                raise ValueError(f"Unexpected training metadata at {path}")
            checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            result = checkpoint["result"]
            if (any(record[key] != value for key, value in result["meta"].items())
                    or metrics != result["metrics"] or best["epoch"] != result["best_epoch"]
                    or best["cal_mrr"] != result["best_cal"]):
                raise ValueError(f"Checkpoint/record mismatch at {path}")
            net = model_for(name, method, checkpoint["state"], data.vocab)
            ident = dict(graph=label(name), method=method, seed=seed)
            training.append(dict(**ident, resumed=record.get("resumed", False),
                                 steps=sum(s["steps"] for s in metrics),
                                 **{k: record[k] for k in ("batch", "lr", "parameters", "best_epoch",
                                    "best_cal", "elapsed", "peak_bytes", "eval_batch", "upstream",
                                    "index_sha256", "checkpoint_sha256")},
                                 config=json.dumps(record["config"], sort_keys=True)))
            history.extend(dict(**ident, **line) for line in metrics)
            for mode in MODES:
                inputs = panels[mode]
                expected = np.load(folder / f"{mode}_rank2_{seed}.npy", "r")
                if (len(expected) != len(rows) or record["panels"][mode]["ranked"] != len(rows)
                        or record["panels"][mode]["rows_sha256"] != data.info["panels"][mode]["rows_sha256"]):
                    raise ValueError("Incomplete replay")
                ref = expected[np.linspace(0, len(rows)-1, n, dtype=int)]
                batches = []
                for i in range(0, n, 8):
                    batch = tuple(x[i:i+8] for x in inputs)
                    x = data.dyg(*batch) if method == "dygformer" else data.craft(*batch, net.length)
                    batches.append(net(*x).numpy())
                logits = np.vstack(batches)
                if not np.isfinite(logits).all():
                    raise ValueError("Nonfinite CPU replay")
                ranks = 2 * rankdata(-logits, method="average", axis=1)[:, 0]
                diff = 2. / ref - 2. / ranks
                scores.append(dict(**ident, panel=mode, lists=n,
                                   positions=int(inputs[-1].numel()), mismatched=int(sum(ref != ranks)),
                                   max_rank_diff=np.abs(ref-ranks).max()/2,
                                   gpu_mrr=(2./ref).mean(), cpu_mrr=(2./ranks).mean(),
                                   mean_delta=diff.mean(), mean_abs_delta=np.abs(diff).mean()))
            del checkpoint, net
    print(name, len(training), "checkpoints verified", sum(r["mismatched"] for r in scores),
          "CPU rank differences", flush=True)
    return training, history, scores


def export(graphs: list[str], dest: Path) -> None:
    tables = [[], [], []]
    for name in graphs:
        for target, values in zip(tables, check(name), strict=True):
            target.extend(values)
    dest.mkdir(parents=True, exist_ok=True)
    for stem, table in zip(("training", "epochs", "replay"), tables, strict=True):
        write_csv(dest / f"{stem}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*")
    args = parser.parse_args()
    if not set(args.graphs).issubset(SETTINGS):
        parser.error("Unknown graphs")
    export(args.graphs or list(SETTINGS), OUT / "partial" / "replay" if args.graphs else OUT)
