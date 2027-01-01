"""Live local status. Count a seed only after both complete rankings exist."""
import argparse
import csv
import json
from datetime import datetime
import time
from pathlib import Path

import numpy as np

from round16.ppr import label
from round16.protocol import load
from round19.craft import SETTINGS
from round20 import OUT, ROUND19
from round20.config import METHODS

NAMES = dict(zip(METHODS, ("CRAFT", "CRAFT-R", "DyGFormer")))


def live() -> list[tuple]:
    out = []
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = proc.read_bytes().decode().split('\0')
            if "round20.experiment" not in args or "--smoke" in args:
                continue
            i = args.index("round20.experiment")
            name, method, *seeds = args[i+1:]
            base = OUT / name / method
            start = next((k for k in seeds if k.isdigit() and
                          not (base/f'done_{k}.json').exists()), None)
            if start is None:
                continue
            status = base / f'progress_{start}.json'
            env = (proc.parent/'environ').read_bytes().split(b'\0')
            gpu = next(e.split(b'=')[1].decode() for e in env if e.startswith(b'CUDA_VISIBLE_DEVICES='))
            line = [gpu, label(name), NAMES[method], start]
            if status.exists():
                r = json.loads(status.read_text())
                rec, cfg = r['metrics'][-1], r['meta']['cfg']
                train = (base/f'trained_{start}.json').exists()
                line += [len(r['metrics']), r['chosen']['epoch'], cfg['patience'],
                         f"{rec['seconds']:.1f}", "测试" if train else "训练"]
            else:
                line += ["—"]*4 + ["初始化或第 1 轮"]
            out.append(line)
        except (OSError, UnicodeDecodeError, StopIteration, ValueError):
            continue
    return sorted(out)


def table(header: list, rows: list) -> str:
    return "\n".join("| "+" | ".join(map(str, line))+" |" for line in
                      [header, ['---']*len(header), *rows])


def save(cache: dict) -> int:
    refs = {}
    with (ROUND19/'seeds.csv').open() as f:
        for r in csv.DictReader(f):
            if r['group'] == 'all' and r['metric']=='mrr':
                refs[r['graph'], r['panel'], r['method']] = float(r['mean'])
    counts, values, total = [], [], 0
    for name in SETTINGS:
        graph = label(name)
        row = [graph]
        for method in METHODS:
            folder = OUT / name / method
            n = sum((folder/f'done_{s}.json').exists() for s in range(5))
            row.append(f'{n}/5')
            total += n
            if n != 5:
                continue
            if (name, method) not in cache:
                weights = load(name)[-1]
                result = [graph, NAMES[method]]
                for side in ("uniform", "original"):
                    mean = np.mean([np.average(2./np.load(folder/f'{side}_rank2_{s}.npy', 'r'),
                                               weights=weights) for s in range(5)])
                    result.extend([f'{mean:.6f}', f'{mean-refs[graph, side, method]:+.6f}',
                                   f'{refs[graph, side, "flow_counts"]-mean:+.6f}'])
                cache[name, method] = result
            values.append(cache[name, method])
        counts.append(row)
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    text = [f"# Round20 进度 · 已完成 {total}/210",
            f"记录时间 {now}。完成一个种子表示训练、验证选模、检查点复载和两套完整排名均已写入。",
            "## 正在执行", table(["GPU", "图", "方法", "种子", "已完成轮次", "当前最佳",
                                "耐心轮数", "上轮秒数", "阶段"], live()),
            "## 双候选完成情况", table(["图", *NAMES.values()], counts),
            "## 五个种子都完成的单图结果",
            "逐图预览未经最终独立复核。每套候选依次列出第 20 轮外部方法 MRR、相对第 19 轮的增量、完整融合减该方法的差值。没有使用未完成的种子计算均值。",
            table(["图", "方法", "统一", "较 R19", "融合减外部", "原始", "较 R19", "融合减外部"], values)]
    tmp = OUT / 'PROGRESS.tmp'
    tmp.write_text("\n\n".join(text)+"\n")
    tmp.replace(OUT/'PROGRESS.md')
    print(now, total, 'of 210 complete', flush=True)
    return total


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    watch = parser.parse_args().watch
    cache = {}
    while save(cache) < 210 and watch:
        time.sleep(120)
