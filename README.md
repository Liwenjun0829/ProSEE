# ProSEE: Propagation-prior-guided Surrogate-assisted Exploration of Equations for Path Loss Modeling

ProSEE contains data preparation and symbolic formula-discovery workflows for
propagation-model studies. The repository separates data, configuration,
implementation, runnable workflows, and generated outputs.

## Project layout

```text
ProSEE/
├── configs/                    # workflow configuration files
├── data/
│   ├── raw/                     # local-only source measurements; not distributed
│   ├── processed/               # reproducible preprocessing outputs
│   └── legacy/                  # retained input datasets
├── artifacts/                  # precomputed project resources
├── preprocessing/               # dataset construction
├── scripts/                     # executable research workflows
├── src/prosee/symbolic/         # symbolic-regression package
├── tests/symbolic/              # regression tests
├── results/                     # core result tables and run metadata
└── outputs/                     # supplementary artifacts and split manifests
```

The package supports configuration, data loading, formula discovery, fitting,
evaluation, and workflow orchestration.

## Running the pipeline

From the project root, create an environment and install the project with the
optional dependencies used for ranking and plots:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ranking,plotting]"
```

Then run the pipeline from the same project root:

```bash
python scripts/run_formula_discovery.py \
  --config configs/formula_discovery/pipeline.json
```

The run script adds the local `src/` directory to Python's import path, so no
machine-specific `PYTHONPATH` setting is needed. The package also exposes
`prosee-symbolic` after installation.

To regenerate the frozen formula and feature packages, use the matching
script for the formula arity:

```bash
python scripts/precompute_formula_features_bivariate.py
python scripts/precompute_formula_features_univariate.py
```

## Running scenarios

Run the scenario scripts from the project root, using the environment installed
above. By default, each script runs ten seeds starting at 1518, for 40 search
iterations. The required source data must be available at the paths in the
scenario configuration; see [Data availability](#data-availability).

| Scenario | Command | Input data |
| --- | --- | --- |
| A2G takeoff and landing | `python scripts/run_a2g_takeoff_landing.py` | Takeoff and landing CSVs |
| A2G cruise | `python scripts/run_a2g_cruise.py` | Cruise CSV |
| Square1 | `python scripts/run_square1.py` | Datasets at 1.4, 28.0, and 3.5 GHz |
| Block1 | `python scripts/run_block1.py` | Processed class-1 datasets at 1.4, 28.0, and 5.9 GHz |
| Maritime | `python scripts/run_maritime.py` | Measured MAT data and cruise CSV |

The scripts accept `--seed-count`, `--target-iterations`,
`--retrain-interval`, and `--n-jobs`; use `--serial-lm` to run fitting
serially. Scenario results are written under `results/`, with supplementary
artifacts and split manifests under `outputs/`.

## Data availability

Scenario runs store core result tables and run summaries under `results/`.
Supplementary artifacts and split-index manifests are stored under `outputs/`.

Raw source measurements are not included in this project distribution and
`data/raw/` is ignored by Git. To reproduce workflows that need raw inputs,
obtain the data from its original provider, place it at the path expected by
the relevant configuration under `data/raw/`, or update that configuration to
point to your local copy. Workflows that depend on raw files cannot run until
those inputs are available. Processed datasets under `data/processed/` and
retained inputs under `data/legacy/` are separate from the raw-data distribution
policy.

Some processed datasets can be regenerated with the scripts under
`preprocessing/` once their source data is available. For example,
`preprocessing/Maritime/build_plot_data_dataset.py` generates the Maritime
processed CSV from the local source MAT file.

The detailed historical pipeline documentation is retained in `docs/`.
