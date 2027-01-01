# Evidence for the manuscript

[Download the analysis archive](https://github.com/xiaobri/KDD2027/releases/download/round39-v1/round39-results.zip) or [read the Chinese report](https://github.com/xiaobri/KDD2027/releases/download/round39-v1/Round39-report-zh.pdf). Extracting the ZIP creates a single directory named round39-results. The original Round39 report predates the extra monotone-oracle calculation and the inclusion of the external snapshot in the paper.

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
