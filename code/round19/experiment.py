"""Fit, select on train-tail MRR, and rank an entire pair of frozen test panels."""
import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from round19 import OUT, SOURCES
from round19.craft import Craft, config
from round19.data import Data, EPOCHS, file_hash, rank2, sample
from round19.dygformer import DyGFormer

METHODS = ("craft", "craft_r", "dygformer")
LR = .0001


def atomic(path: Path, result: dict) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def init() -> None:
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose a single GPU")
    free, total = torch.cuda.mem_get_info()
    cap = min(12 * 2**30, int(.7 * free))
    if cap < 3 * 2**30:
        raise RuntimeError("Insufficient free GPU memory")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    torch.backends.cuda.matmul.allow_tf32 = True
    print("GPU", os.getenv("CUDA_VISIBLE_DEVICES"), "cap", cap / 2**30, flush=True)


class Job:
    def __init__(self, data: Data, method: str, seed: int, batch: int, smoke: bool):
        self.data = data
        self.method = method
        self.dyg = method == "dygformer"
        self.seed = seed
        self.name = data.info["name"]
        self.batch = batch
        self.smoke = smoke
        self.root = OUT / ("smoke" if smoke else ".") / self.name / method
        self.root.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.root / f"best_{seed}.pt"
        self.done = self.root / f"done_{seed}.json"
        self.start = time.monotonic()
        torch.manual_seed(seed)
        if self.dyg:
            self.model = DyGFormer().cuda()
            cfg = dict(length=32, patch=16, channels=32, layers=2, heads=2, time=100, dropout=.1)
        else:
            self.model = Craft(self.name, method == "craft_r", data.vocab)
            cfg = config(self.name)
        self.meta = dict(name=self.name, method=method, seed=seed, smoke=smoke, config=cfg,
                         upstream=SOURCES["DyGLib" if self.dyg else "CRAFT"],
                         index_sha256=file_hash(data.root / "index.json"), lr=LR,
                         epochs=1 if smoke else EPOCHS, batch=data.info["split"]["train_rows"]//256,
                         parameters=sum(x.numel() for x in self.model.parameters()))

    def forward(self, batch: tuple[Tensor, ...]) -> Tensor:
        if self.dyg:
            return self.model(*self.data.dyg(*batch))
        return self.model(*self.data.craft(*batch, self.model.length))

    @torch.inference_mode()
    def evaluate(self, panel: tuple[Tensor, ...], mode: str) -> np.ndarray:
        self.model.eval()
        n = len(panel[0])
        if self.smoke:
            n = min(1024, n)
        width = panel[2].size(1)
        out = torch.empty(n, device="cuda", dtype=torch.uint8)
        batch = self.batch * (4 if width < 30 else 1)
        chunk = (65536 // batch + 1) * batch
        for start in range(0, n, chunk):
            stop = min(n, start+chunk)
            part = tuple(x[start:stop].cuda(non_blocking=True) for x in panel)
            for i in range(0, stop-start, batch):
                sl = slice(i, i + batch)
                z = self.forward(tuple(x[sl] for x in part))
                out[start+i:min(stop, start+i+batch)] = rank2(z)
                if start == i == 0:
                    # Check the first midranks with a separate CPU count.
                    values = z[:16].cpu().numpy()
                    expected = (1 + (values > values[:, :1]).sum(1)
                                + (values >= values[:, :1]).sum(1))
                    np.testing.assert_array_equal(expected, out[:len(values)].cpu().numpy())
            del part
            if n > 500000 and (stop == n or stop // 500000 != start // 500000):
                torch.cuda.synchronize()
                self.log(mode, stop, "/", n)
        result = out.cpu().numpy()
        if result.min() < 2 or result.max() > 2 * width:
            raise ValueError(f"Invalid rank or nonfinite logit in {mode}")
        return result

    def log(self, *args) -> None:
        print(self.name, self.method, self.seed, round(time.monotonic()-self.start, 2),
              *args, flush=True)

    def train(self) -> dict:
        train, shuffle = self.data.training(self.seed)
        cal = tuple(x.cuda() for x in self.data.panel("cal"))
        batch = self.meta["batch"]
        opt = torch.optim.Adam(self.model.parameters(), lr=LR, fused=not self.dyg, foreach=self.dyg, capturable=True)
        ix = torch.empty(batch, device="cuda", dtype=torch.long)
        epoch = torch.empty(1, device="cuda", dtype=torch.long)
        def update() -> Tensor:
            opt.zero_grad(set_to_none=True)
            z = self.forward(sample(train, ix, epoch))
            if self.dyg:
                loss = .5 * (F.softplus(-z[:, 0]) + F.softplus(z[:, 1])).mean()
            else:
                loss = self.model.model.loss_fct(z[:, 0], z[:, 1])
            loss.backward()
            opt.step()
            return loss.detach()
        graph = None
        metrics, best, best_state = [], -1., None
        for e in range(self.meta["epochs"]):
            self.model.train()
            epoch.fill_(e)
            values = []
            for i, rows in enumerate(shuffle[e].split(batch)):
                ix.copy_(rows)
                if i == 4 and graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph), torch.device("cuda"):
                        captured = update()
                if graph is None:
                    loss = update()
                else:
                    graph.replay()
                    loss = captured
                values.append(loss.clone())
                if self.smoke and i == 15:
                    break
            loss = torch.stack(values).mean().item()
            score = float((2. / self.evaluate(cal, "cal")).mean())
            if not np.isfinite(loss):
                raise ValueError("Non-finite loss")
            metrics.append(dict(epoch=e+1, loss=loss, cal_mrr=score, steps=len(values)))
            if score > best:
                best = score
                best_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
            self.log("epoch", e+1, "loss", round(loss, 6), "cal", round(score, 6),
                     "peak_MB", torch.cuda.max_memory_allocated()//1000000)
        result = dict(meta=self.meta, metrics=metrics, best_epoch=int(np.argmax(
            [m["cal_mrr"] for m in metrics])) + 1, best_cal=best)
        tmp = self.checkpoint.with_suffix(".tmp.pt")
        torch.save(dict(result=result, state=best_state), tmp)
        tmp.replace(self.checkpoint)
        return result

    def run(self) -> None:
        restored = not self.smoke and self.checkpoint.exists()
        if self.smoke or not self.checkpoint.exists():
            self.train()
            gc.collect()
            torch.cuda.empty_cache()
        checkpoint = torch.load(self.checkpoint, weights_only=True, map_location="cpu")
        result = checkpoint["result"]
        if result["meta"] != self.meta:
            raise ValueError("Wrong configuration for resume")
        self.model.load_state_dict(checkpoint["state"])
        del checkpoint
        cal = self.evaluate(self.data.panel("cal"), "cal")
        if abs((2. / cal).mean() - result["best_cal"]) > 1e-6:
            raise ValueError("Restored score mismatch")
        panels = {}
        for mode in ("original", "uniform"):
            ranks = self.evaluate(self.data.panel(mode), mode)
            path = self.root / f"{mode}_rank2_{self.seed}.npy"
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, ranks)
            tmp.replace(path)
            panels[mode] = dict(**self.data.info["panels"][mode], rank2_sha256=file_hash(path),
                                ranked=len(ranks))
            self.log("ranked", mode, len(ranks))
        atomic(self.done, dict(**self.meta, metrics=result["metrics"], best_epoch=result["best_epoch"],
                               best_cal=result["best_cal"], checkpoint_sha256=file_hash(self.checkpoint),
                               panels=panels, elapsed=time.monotonic()-self.start, eval_batch=self.batch,
                               peak_bytes=torch.cuda.max_memory_allocated(), resumed=restored))
        self.log("done")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("method", choices=METHODS)
    p.add_argument("seeds", nargs="+", type=int, choices=range(5))
    p.add_argument("--batch", type=int)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        p.error("Duplicate seeds")
    folder = OUT / ("smoke" if args.smoke else ".") / args.name / args.method
    folder.mkdir(exist_ok=True, parents=True)
    # Reserve the whole bundle before creating a CUDA context. An independent
    # launch can wait for the owner, then skip its completed trials safely.
    locks = []
    for seed in sorted(args.seeds):
        lock = (folder / f"job_{seed}.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        locks.append(lock)
    pending = [s for s in args.seeds if args.smoke or not (folder / f"done_{s}.json").exists()]
    if not pending:
        return
    init()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = Data(args.name)
        for seed in pending:
            torch.cuda.reset_peak_memory_stats()
            job = Job(data, args.method, seed,
                      args.batch or (256 if args.method == "dygformer" else 384), args.smoke)
            job.run()
            del job
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
