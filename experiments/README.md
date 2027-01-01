# Reproducing the analysis

## Scope

Use the root README to verify the public paper tables. This runs without PyTorch, CUDA, original graph histories or model checkpoints. The release contains reduced diagnostics for reporting. These diagnostics cannot serve as training data.

The source is organized by the experiment stages that created each dependency. The main model uses code/round17 and code/round18 with modules from earlier rounds. The benchmark drivers live in code/round19 and code/round20. Round39 reuses the list order, per-graph neural scores, diffusion moments and temporal holdouts that were frozen before these experiments. The numbered folders are not a request to train every historical model.

## Native tests

Use Python 3.10, a C++17 compiler with OpenMP, development headers for the selected Python and a compatible PyTorch installation. Run the following commands from the repository root in an isolated environment.

```bash
python -m pip install -r code/requirements.txt
PYTHON=python bash run_tests.sh
PYTHON=python CUDA_VISIBLE_DEVICES="" bash code/run_tests.sh
```

The first script builds local C++ extensions and runs six targeted tests, including exact oracle cases, mixed-score feasibility, permutation invariance, candidate sampling and time order. The upstream suite skips optional tests when specific GPU capabilities, vendor trees or opt-in flags are missing.

## Full historical replay

The full experiment is a cache-based research pipeline. LP_ROOT must point to a prepared data workspace with data, vendor and runs directories. The repository does not download the entire benchmark or reconstruct every intermediate cache from raw data. Keep outputs isolated from any running experiment. The supplied launchers record the original server layout with GPU IDs 0, 2 and 6 and fixed CPU affinities. Adjust local affinities before using another machine.

1. Use [the training protocol](../code/round17/README.md) and [the matched calibration design](../code/round18/README.md). Their inputs include the preprocessed Round7 streams, Round15 feature data and Round16 candidate, prefix and replay caches. The data readers and C++ kernels are under code/. The original graph and candidate conventions must match before analysis.
2. Round39 expects LP_ROOT/runs/round17 and round18 for the frozen scores and coefficients. It also reads LP_ROOT/runs/round38/out for profiles, calibration rows, matching fitted models and block sums. Earlier-period arrays are required at LP_ROOT/runs/round25/checks on the four media graphs and LP_ROOT/runs/round30/checks on the others. Historical Round21 and Round38 modules are provided as supporting source. The reduced results archive cannot replace these caches.
3. With the caches available, run the native tests first. Copy the extracted round39-results/prior/ into experiments/round39/prior/. In a clean source checkout set LP_ROOT and PYTHON, then run bash experiments/round39/reproduce.sh. Its output directory must be empty. This launches full scoring and writes new diagnostics. Rendering the Chinese report also requires librsvg, Cairo, Pango, PyGObject, a CJK font and a suitable PDF_PYTHON. The archived patch script documents a duplicate-position repair already incorporated in the scoring code. Do not apply it again.
4. [The external budget notes](../code/round20/README.md) list the pinned CRAFT, DyGLib, DyGLib_TGB and TGB-Seq dependencies and required caches. To rebuild external.csv from the same snapshot, run python tools/external.py "$LP_ROOT/runs" external.csv. The exporter verifies file digests and row and candidate hashes against the original evaluation. The common-subset check in tools/tables.py intentionally fails if the coverage changes. A new comparison then requires an explicit update of the manuscript and tables.
5. For a full local run with the original runs/round39 directory and all previous inputs, python tools/bundle.py "$LP_ROOT/runs" new/round39-results creates the compact analysis release. Run the verifier before distributing it.

The project adapts the evaluation protocol across several implementations. The original benchmark papers and baseline references are listed in [the bibliography](../paper/references.bib). The public release contains no vendor source tree.
