"""Full supervised epochs, native validation and strict author stopping rules."""
import argparse
from collections import Counter
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from round19.craft import Craft
from round19.data import file_hash, rank2
from round19.experiment import atomic
from round20 import OUT
from round20.config import METHODS, settings, improved
from round20.data import Data, Batch, take
from round20.metrics import binary


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix('.tmp.pt')
    torch.save(data, tmp)
    tmp.replace(path)


def load(path: Path) -> dict:
    return torch.load(path, weights_only=True, map_location='cpu')


def init() -> None:
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU")
    free, total = torch.cuda.mem_get_info()
    cap = min(30 * 2**30, int(free*.76))
    torch.cuda.set_per_process_memory_fraction(cap/total)
    torch.backends.cuda.matmul.allow_tf32 = True
    print("GPU", os.environ.get('CUDA_VISIBLE_DEVICES'), "cap GiB", cap/2**30, flush=True)


def build(name: str, method: str, vocab: int) -> torch.nn.Module:
    if method == 'dygformer':
        if name == 'UCI':
            from round20.dygformer import DyGFormer
        else:
            from round20.fast_dyg import DyGFormer
        return DyGFormer(name).cuda()
    return Craft(name, method == "craft_r", vocab)


class Job:
    def __init__(self, root: Path, data: Data, method: str, seed: int, smoke: bool):
        self.data, self.cfg = data, data.cfg
        self.name, self.method, self.seed = data.name, method, seed
        self.batch = self.cfg["batch"]
        self.dyg = method == "dygformer"
        self.root, self.smoke = root, smoke
        self.start = time.monotonic()
        self.checkpoint = root / f'best_{seed}.pt'
        self.progress = root / f'progress_{seed}.json'
        self.resume = root / f'latest_{seed}.pt'
        self.trained = root / f'trained_{seed}.json'
        self.metrics = []
        self.chosen = None
        self.optimizer = self.embedding = None
        self.elapsed, self.peak, self.restarts = 0., 0, 0
        torch.manual_seed(seed)
        self.model = build(self.name, method, data.full.vocab)
        self.meta = dict(name=self.name, method=method, seed=seed, cfg=self.cfg,
                         n_train=len(data.train[0]), n_val=len(data.val[0]),
                         smoke=smoke, digests=data.digests,
                         parameters=sum(p.numel() for p in self.model.parameters()))
        self.buffers = tuple(torch.empty_like(x[:self.batch]) for x in data.train[:2]) + (
            torch.empty((self.batch, 2), device='cuda', dtype=torch.int32),
            torch.empty((self.batch, 3), device='cuda', dtype=torch.int32))
        self.cache = {}
        self.steps = 0

    def log(self, *args) -> None:
        print(self.name, self.method, self.seed, round(time.monotonic()-self.start, 2),
              *args, flush=True)

    def setup(self) -> None:
        params = list(self.model.parameters())
        if not self.dyg and self.data.full.vocab >= 100000:
            from round20.embedding import EmbeddingAdam
            table = self.model.model.node_embedding
            params = [p for p in params if p is not table.weight]
            self.embedding = EmbeddingAdam(table)
        self.optimizer = torch.optim.Adam(params, lr=self.cfg['lr'], fused=not self.dyg,
                                          foreach=self.dyg, capturable=True)
        state = None
        if not self.smoke and self.resume.exists():
            prev = load(self.resume)
            if prev["meta"] != self.meta:
                raise RuntimeError("Cannot resume after a change in settings")
            self.model.load_state_dict(prev["state"])
            self.optimizer.load_state_dict(prev["opt"])
            if self.embedding:
                self.embedding.load_state_dict(prev["embedding"])
            self.metrics = prev["metrics"]
            self.chosen = prev["chosen"]
            self.elapsed, self.peak = prev["elapsed"], prev["peak"]
            self.restarts = prev["restarts"]+1
            state = prev["data"]
            torch.cuda.set_rng_state(prev["rng"])
            self.log("resuming after epoch", len(self.metrics))
        self.data.seed(self.seed, state)

    def update(self, batch: Batch, shape: tuple) -> Tensor:
        self.optimizer.zero_grad(set_to_none=True)
        if self.dyg:
            from round20.pairs import pairs
            z = pairs(self.model, self.data.hist, batch, shape, self.cfg)
            y = torch.zeros_like(z)
            y[:, 0] = 1.
            loss = F.binary_cross_entropy(z.sigmoid(), y)
        else:
            seq, ids, dt = self.data.hist.craft(*batch, self.model.length)
            if self.embedding:
                self.embedding.zero_grad(set_to_none=True)
                self.embedding.prepare(seq, ids)
            z = self.model(seq, ids, dt)
            loss = self.model.model.loss_fct(z[:, 0], z[:, 1])
        loss.backward()
        self.optimizer.step()
        if self.embedding:
            self.embedding.step()
        return loss.detach()

    def step(self, batch: Batch, shape: tuple, use_graph: bool) -> Tensor:
        self.steps += 1
        if self.steps <= 4 or not use_graph or len(batch[0]) != self.batch:
            return self.update(batch, shape)
        for x, y in zip(self.buffers, batch):
            x.copy_(y)
        if shape not in self.cache:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.device("cuda"):
                value = self.update(self.buffers, shape)
            self.cache[shape] = (graph, value)
        graph, value = self.cache[shape]
        graph.replay()
        return value

    def epoch(self, e: int) -> dict:
        self.model.train()
        panel = self.data.epoch()
        n = len(panel[0])
        if self.smoke:
            n = min(n, self.batch*128+1)
            panel = take(panel, 0, n)
        losses = torch.empty(math.ceil(n/self.batch), device='cuda')
        skipped, plans = set(), None
        if self.dyg:
            from round20.pairs import plans_for
            plans = plans_for(self.data.hist, panel, self.cfg)
            popular = {key for key, _ in Counter(plans).most_common(3)}
        else:
            usable = panel[3][:, 0] > self.data.hist.offset[panel[0]]
            if n % self.batch:
                usable = F.pad(usable, (0, self.batch - n%self.batch))
            skipped = set(torch.where(~usable.view(-1, self.batch).any(1))[0].tolist())
        start = time.monotonic()
        steps = 0
        for i, begin in enumerate(range(0, n, self.batch)):
            if i in skipped:
                continue
            shape = plans[i] if plans is not None else ()
            use_graph = (not self.dyg or shape in self.cache or
                         (len(self.cache) < 3 and shape in popular))
            losses[steps] = self.step(take(panel, begin, begin+self.batch), shape, use_graph)
            steps += 1
            if i in (1000, 5000) or (i+1) % 25000 == 0:
                torch.cuda.synchronize()
                self.log("epoch", e, i+1, "/", len(losses), "ms/batch",
                         round((time.monotonic()-start)*1000/(i+1), 3))
        loss = losses[:steps].mean().item()
        if not math.isfinite(loss) or steps + len(skipped) != len(losses):
            raise RuntimeError("Invalid epoch")
        if self.embedding:
            self.embedding.flush()
        return dict(epoch=e, steps=steps, skipped=len(skipped), rows=n, loss=loss)

    @torch.inference_mode()
    def validate(self) -> dict:
        self.model.eval()
        panel = self.data.val
        if self.smoke:
            panel = take(panel, 0, self.batch*3+1)
        if self.dyg:
            from round20.pairs import validation
            return validation(self.model, self.data.full, panel, self.cfg)
        scores = torch.empty(len(panel[0]), 2, device='cuda')
        for i in range(0, len(scores), 4096):
            inputs = self.data.full.craft(*take(panel, i, i+4096), self.model.length)
            scores[i:i+4096] = self.model(*inputs)
        return binary(scores, self.batch)

    def status(self) -> dict:
        self.peak = max(self.peak, torch.cuda.max_memory_allocated())
        return dict(meta=self.meta, metrics=self.metrics, chosen=self.chosen,
                    elapsed=time.monotonic()-self.start+self.elapsed,
                    peak=self.peak, restarts=self.restarts)

    def train(self) -> None:
        self.setup()
        limit = 2 if self.smoke else self.cfg["epochs"]
        for e in range(len(self.metrics)+1, limit+1):
            start = time.monotonic()
            current = self.epoch(e)
            train_seconds = time.monotonic()-start
            val = self.validate()
            current.update(val, train_seconds=train_seconds, seconds=time.monotonic()-start)
            self.metrics.append(current)
            better = improved(self.cfg["criterion"], current, self.chosen)
            if better:
                self.chosen = current
                save(self.checkpoint, dict(state=self.model.state_dict(), meta=self.meta, best=current))
            self.log("complete", current, "best", self.chosen['epoch'])
            status = self.status()
            atomic(self.progress, status)
            if e == limit or e-self.chosen["epoch"] >= self.cfg["patience"]:
                break
            # At least one durable training restart per epoch on large graphs.
            if current["seconds"] >= 20 or e % 5 == 0 or self.smoke:
                save(self.resume, dict(**status, state=self.model.state_dict(),
                                      opt=self.optimizer.state_dict(),
                                      embedding=self.embedding.state_dict() if self.embedding else None,
                                      rng=torch.cuda.get_rng_state(), data=self.data.state()))
        best = load(self.checkpoint)
        if best['best'] != self.chosen or best['meta'] != self.meta:
            raise RuntimeError("Best checkpoint mismatch")
        self.model.load_state_dict(best['state'])
        check = self.validate()
        if max(abs(check[k]-self.chosen[k]) for k in check) > 1e-6:
            raise RuntimeError(f"Reloaded validation mismatch {check} vs {self.chosen}")
        atomic(self.trained, dict(**self.status(), check=check,
                                  checkpoint_sha256=file_hash(self.checkpoint)))
        self.resume.unlink(missing_ok=True)
        self.log("trained", len(self.metrics), "epochs, selected", self.chosen)

    @torch.inference_mode()
    def test(self) -> None:
        result = json.loads(self.trained.read_text())
        if (result["meta"] != self.meta or
                file_hash(self.checkpoint) != result["checkpoint_sha256"]):
            raise ValueError("Test requested with wrong model")
        self.model.load_state_dict(load(self.checkpoint)['state'])
        self.model.eval()
        panels = {}
        t0 = time.monotonic()
        for side in ("uniform", "original"):
            panel = self.data.full.panel(side)
            n = min(1024, len(panel[0])) if self.smoke else len(panel[0])
            if self.dyg:
                from round20.pairs import test_ranks
                ranks = test_ranks(self.model, self.data.full, take(panel, 0, n), self.cfg)
            else:
                ranks = torch.empty(n, dtype=torch.uint8, device='cuda')
                for i in range(0, n, 1024):
                    part = tuple(x[i:min(n, i+1024)].cuda(non_blocking=True) for x in panel)
                    scores = self.model(*self.data.full.craft(*part, self.model.length))
                    ranks[i:i+1024] = rank2(scores)
                ranks = ranks.cpu().numpy()
            if len(ranks) != n or ranks.min() < 2 or ranks.max() > 2*panel[2].size(1):
                raise ValueError('Invalid test ranks')
            path = self.root / f'{side}_rank2_{self.seed}.npy'
            tmp = path.with_suffix('.tmp.npy')
            np.save(tmp, ranks)
            tmp.replace(path)
            panels[side] = dict(**self.data.full.info["panels"][side],
                                ranked=n, rank2_sha256=file_hash(path))
            self.log('ranked', side, n)
        result.update(panels=panels, eval_seconds=time.monotonic()-t0,
                      peak=max(result["peak"], torch.cuda.max_memory_allocated()))
        atomic(self.root / f'done_{self.seed}.json', result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("seeds", nargs='+', type=int, choices=range(5))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    root = OUT / ('smoke' if args.smoke else '.') / args.name / args.method
    root.mkdir(exist_ok=True, parents=True)
    cfg = settings(args.name, args.method)
    data = None
    init()
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            with (root / f'job_{seed}.lock').open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                if not args.smoke and (root / f'done_{seed}.json').exists():
                    continue
                data = data or Data(args.name, cfg)
                torch.cuda.reset_peak_memory_stats()
                job = Job(root, data, args.method, seed, args.smoke)
                if args.smoke or not job.trained.exists():
                    job.train()
                if not args.train_only:
                    del job
                    gc.collect()
                    torch.cuda.empty_cache()
                    job = Job(root, data, args.method, seed, args.smoke)
                    job.test()
                del job
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
