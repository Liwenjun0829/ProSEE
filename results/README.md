# Results directory

New runs keep concise scientific results and run metadata here. Experiment
tables include Pareto fronts, per-dataset fits, validation/test metrics,
hypervolume series, configurations, and cross-seed summary tables.

- `experiments/<scene>/main/`: main formula-search results.
- `experiments/<scene>/pysr/`: PySR baseline results.
- `formula_discovery/`: core results from the general formula-discovery run.

Supplementary artifacts use the same relative layout under `outputs/`. This
includes plots, logs, diagnostics, fitted ranking models, intermediate tables,
and split-index manifests under `outputs/splits/`.

Generated files are ignored by Git; this README and directory markers keep the
standard layout available in a fresh checkout.
