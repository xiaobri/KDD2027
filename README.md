# Recovering Jointly Missed Links in Temporal Graphs with Last-Hop Evidence

[Read the paper](paper/main.pdf) · [主表逐图对比](results/COMPARISON.md) · [LaTeX source](paper/main.tex) · [Experiment results](https://github.com/xiaobri/KDD2027/releases/tag/round39-v2) · [Chinese report](https://github.com/xiaobri/KDD2027/releases/download/round39-v2/Round39-report-zh.pdf)

This repository contains a **research manuscript draft**, its model implementation and a reproducible analysis of two frozen predictors on temporal graphs. The manuscript uses the [KDD 2027 Research Track review format](https://kdd2027.kdd.org/research-track-call-for-papers/). The public repository identifies the account owner. Use the anonymous PDF separately for double-blind review.

## Scientific question

When diffusion and a temporal predictor both prefer a wrong destination, can any common weighting of their scores recover the observed link? We test feasibility per query. Then we measure what candidate-level reranking adds, first using ordinary scores and history, then using the distribution of final-step diffusion support.

| Candidate lists | Scalar oracle recovery on joint misses | Score control recovery | Last-hop recovery | Score MRR | Last-hop MRR |
|---|---:|---:|---:|---:|---:|
| Original | 1.62% | 3.68% | 4.63% | 0.784782 | 0.786403 |
| Uniform historical | 1.56% | 3.91% | 4.84% | 0.789246 | 0.791493 |
| Earlier interval | 1.57% | 3.96% | 4.97% | 0.783221 | 0.785327 |

The first three numeric columns condition on both branches failing to rank the target uniquely first. The last two use all queries. The oracle knows the correct target. It still has higher overall Hits@1. Under uniform candidates, 93.54% of the net MRR gain over the matched control comes from queries for which a scalar mixture cannot win. A separate within-query permutation and refitting check measures the role of the feature assignment.

## Comparison with reported results

[Table 1](paper/main.pdf#page=4) compares the original-candidate panel with [Yi et al., NeurIPS 2025, Tables 2–3](https://proceedings.neurips.cc/paper_files/paper/2025/file/036912a83bdbb1fd792baf6532f102d8-Paper-Conference.pdf#page=8) and [Fei et al., Tables 1–2](https://arxiv.org/pdf/2610.38385v2#page=6) from an [ICLR 2027 submission](https://openreview.net/forum?id=f9ys7RS1iT). Last-Hop averages **0.786403** MRR across the 14 shared graphs. The graph-wise maximum over the two papers averages **0.756864**. At published precision, Last-Hop scores higher on 12 graphs, ties on tgbl-flight and trails CRAFT-R on tgbl-coin. The cross-paper comparison is descriptive because candidate construction and history updates can differ. See the [per-graph CSV](https://github.com/xiaobri/KDD2027/releases/download/round39-v2/published-comparison.csv) and [source checks](results/README.md#checking-table-1).

The two full panels cover 14 graphs, five seeds and 22,190,087 weighted events per panel. At the baseline snapshot, CRAFT and CRAFT-R each have 70 completed graph/seed pairs and DyGFormer has 65. The five missing validation-selected runs all concern tgbl-flight. [Table 2](paper/tables/baselines.tex) reports a common 13-graph comparison and leaves the unavailable 14-graph mean blank. External training budgets and negative exposure differ. All earlier fixed-update baselines are included in the release.

## Verify the reported results on CPU

The [results archive](https://github.com/xiaobri/KDD2027/releases/download/round39-v2/round39-results.zip) contains the tables, paired block sums, group statistics, selected diagnostic arrays and a file manifest. Python 3.10 with NumPy 2.2.6 and pandas 2.3.3 was used for the numeric reconstruction. Use a virtual environment and run from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 pandas==2.3.3
curl -fL -o round39-results.zip https://github.com/xiaobri/KDD2027/releases/download/round39-v2/round39-results.zip
sha256sum -c results/SHA256SUMS
PYTHON=python bash tools/verify.sh round39-results.zip
```

The verifier checks the internal manifest, regenerates 18 Round39 CSVs in a temporary directory, checks the mathematical partitions and the LastFM example, and compares the LaTeX table bodies and figure data. The external CSV is a frozen input to this check. [tools/external.py](tools/external.py) recomputes it from original ranking files when those are available. See [the results guide](results/README.md) for denominators and limitations.

## Build the manuscript

Use a current TeX Live with acmart, ACM-Reference-Format, TikZ, latexmk and BibTeX. The included PDF was built with acmart 2.22. No private paths or downloaded figure assets are needed.

```bash
bash paper/build.sh
```

The output is [paper/main.pdf](paper/main.pdf). All charts use vector primitives. [Figure 3](paper/figures/graphs.tex) reads its coordinates from the numerical exhibits.

## Source map

| Component | Entry point |
|---|---|
| Time-decayed PPR and final-step moments | [diffusion](code/round13/ppr.cpp), [contribution accumulation](code/round15/flow.cpp) |
| Temporal branch | [records](code/round9/paths.cpp), [Sum8 pooling](code/round13/model.py), [training](code/round17/train.py) |
| Last-hop and score control | [features](code/round15/correction.py), [matched design](code/round18/fit.py) |
| Feasibility and interventions | [ranking](experiments/round39/src/rank39.py), [permutation and training](experiments/round39/src/model39.py), [finer strata](experiments/round39/src/tight39.py) |
| Aggregation and recovery | [paired estimates](experiments/round39/src/stats39.py), [recovery](experiments/round39/src/recovery39.py) |
| External baselines | [fixed updates](code/round19/README.md), [validation selection](code/round20/README.md) |

The source snapshot includes the dependency modules of the original implementation and the Round39 experiment scripts. [Reproduction notes](experiments/README.md) distinguish the CPU analysis, native tests, and full reruns from historical caches. Raw datasets, per-event ranking files, trained checkpoints, credentials, binary extensions and machine logs are excluded. Upstream software and datasets remain subject to their own terms.
