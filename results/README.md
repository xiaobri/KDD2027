# Evidence for the manuscript

[Download the analysis archive](https://github.com/xiaobri/KDD2027/releases/download/round39-v2/round39-results.zip) or [read the Chinese report](https://github.com/xiaobri/KDD2027/releases/download/round39-v2/Round39-report-zh.pdf). Extracting the ZIP creates a single directory named round39-results. The original Round39 report predates the extra monotone-oracle calculation and the inclusion of the external snapshot in the paper.

| Archive path | Contents |
|---|---|
| final/scores.csv | Five seed columns, graph means and graph-balanced averages |
| final/contrasts.csv, final/by_graph.csv | Paired changes, graph counts, bootstrap intervals and leave-one-graph-out estimates |
| final/groups.csv, final/changes.csv | Partition masses, conditional scores, gains and losses |
| final/recovery.csv, final/recovery_contrasts.csv | Joint-miss recovery and excess event mass over the scalar oracle |
| final/exposure.csv, final/certificate*.csv, final/rewiring.csv | Feature reassignments, component tests and a separate transition-graph analysis |
| final/heldout*.csv, final/calibration.csv, final/switches.csv | Candidate shift and calibration holdouts |
| final/audit.csv, final/cases.csv | Numerical checks and post hoc examples with benchmark identifiers |
| external.csv | Per-seed MRR from fixed-update and validation-selected baselines on identical candidates |
| out/, prior/ | Reduced inputs for CPU analysis and reference tables for consistency checks |
| ROUND39.pdf, ROUND39.html, ROUND39.md | Original experiment report in Chinese |

**Read the denominators carefully.** In groups.csv, rr_mass and hit_mass use all events within a graph. The rr and hr fields condition within a graph before averaging. The manuscript's joint-miss recovery first normalizes each graph and seed to equal total mass, then divides the joint hit mass by the joint miss mass. A9 is Score. A10 is Last-hop. The earlier interval has already been used in development. It is a consistency check.

The release contains metrics, selected sufficient statistics and audit records. It does not include interaction streams, complete candidate IDs or trained model weights. No incomplete run contributes to an average. There are 420 graph, seed, model and panel rows in external.csv, including 10 empty validation-selected cells for tgbl-flight. Run tools/check_claims.py on the extracted directory to verify the percentages in the abstract.

## Checking Table 1

[Table 1 in Chinese](COMPARISON.md) explains the two sources and the limits of the comparison. [references.csv](references.csv) records the reported means and CRAFT uncertainties in **MRR × 100**. The [comparison CSV](https://github.com/xiaobri/KDD2027/releases/download/round39-v2/published-comparison.csv) uses **MRR from 0 to 1**. The reported_best column takes the largest published value for each graph across all methods in the four cited tables. A method that ties for best appears in reported_winner. The gap_raw column uses the full local last_hop mean. The gap_display and vs_reported columns use the precision of the reports. Macro averages use full available precision.

The public [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/036912a83bdbb1fd792baf6532f102d8-Paper-Conference.pdf#page=8) and [arXiv v2](https://arxiv.org/pdf/2610.38385v2#page=6) supply the printed values. The audit checks PDF hashes, compares all shared baseline entries, and includes SGNN-HN from Yi et al. It treats tgbl-flights and tgbl-flight as aliases and keeps Flights separate. To rerun it with Poppler installed, save those two PDFs locally as yi.pdf and fei.pdf, then run the following from the repository root with Python 3.10 and the dependencies in the main README.

```bash
python tools/audit_sources.py yi.pdf fei.pdf
unzip -q round39-results.zip
curl -fL -o ppr-replay.csv https://github.com/xiaobri/KDD2027/releases/download/round39-v2/ppr-replay.csv
python tools/comparison.py round39-results --output published-comparison.csv --replay ppr-replay.csv
```

The optional replay file contains 14 frozen PPR diagnostic rows. The check compares paper_comparison_mrr against the published Decay column and original_strict against Round39. The paper-style diagnostic changes the update schedule on four graphs and separates the two node roles on tgbl-review. Local rows in the main table always use strict timestamp refresh and the project's graph identifiers. The original results ZIP and Chinese experiment report are unchanged from the first release. The two new CSVs are separate release assets.
