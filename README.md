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

The repository declares Python `>=3.9`; the versioned environment recorded for
this project uses Python 3.9.25. `requirements.txt` pins the third-party
libraries to the versions installed in that environment. From the project
root, create an environment, install the dependencies, and install the project:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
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

### Complete Block1 workflow, including fine-grained classification

Block1 has three stages: build the initial two-class datasets from raw channel
records, run the formula-discovery experiment on Class 1, and optionally refine
the two classes using the formula structures repeated across experiment seeds.
The repository includes the processed CSVs used by the main experiment, but the
raw NPZ records and transmitter-pose file are local inputs and are not included.

#### 1. Build the initial Class 1 and Class 2 datasets (when starting from raw data)

Place the raw data in the following layout (or pass another root with
`--input-root`):

```text
data/raw/Block1/
├── RoofLidar_world_pose.json
├── f1p4GHz_V/*.npz
├── f5p9GHz_V/*.npz
└── f28p0GHz_V/*.npz
```

Each NPZ record needs `a_real`, `a_imag`, and `uav_pos`. The builder reads the
transmitter position from `RoofLidar_world_pose.json`, calculates Tx–Rx
distance, receiver height, and path loss, then drops invalid records. It selects
an XGBoost regressor by validation RMSE, generates out-of-fold predictions,
and assigns Class 2 to records whose absolute residual exceeds the MAD-based
threshold; the rest are Class 1. It writes the combined classification and the
two class-specific CSVs under `data/processed/Block1/<frequency>/`.

Install the project dependencies and run from the project root:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python preprocessing/Block1/build_standardized_dataset_classwise.py
```

`requirements.txt` pins the runtime imports across the repository, including
the optional PyTorch structure-screening and PySR workflows. PySR may also
install or require a compatible Julia runtime; see the PySR documentation if
you use those scripts. The main Block1 pipeline itself uses the listed Python
packages and does not need a YAML configuration file; its experiment settings
are in `configs/experiments/block1.json`.

Useful options include `--input-root`, `--tx-pose`, `--output-dir`, `--datasets`
(one or more of `f1p4GHz_V`, `f5p9GHz_V`, `f28p0GHz_V`), `--validation-size`,
`--oof-folds`, `--mad-z`, and `--random-state`. Run the script with `--help` for
the defaults. If you use the included processed class CSVs, skip this stage.

#### 2. Run the Block1 formula-discovery experiment

```bash
python scripts/run_block1.py
```

This runs experiment 059 using the Class 1 CSVs for all three frequencies.
The mapping is `freq1` = 1.4 GHz, `freq2` = 28.0 GHz, and `freq3` = 5.9 GHz.
The default is ten seeds starting at 1518 and 40 search iterations. The runner
also accepts `--seed-count`, `--target-iterations`, `--retrain-interval`, and
`--n-jobs`; use `--serial-lm` for serial fitting. Results, including each
seed's Pareto front and the cross-seed repeated-structure summary, are written
under `results/experiments/block1/main/`.

#### 3. Refine the classes using repeated formula structures

After the Block1 experiment has completed, run:

```bash
python scripts/run_block1_fine_grained_classification.py
```

The script chooses the newest complete Block1 experiment and a leading formula
structure found in at least two completed seeds. For each frequency it loads
both initial class CSVs, splits each class into halves A and B, and iteratively
assigns rows to the formula variant with the smaller absolute residual while
refitting constants. It evaluates each half using fits from the other half
(A-to-B and B-to-A), then combines per-seed class assignments by majority vote;
ties retain the original class. Frequencies without enough rows in both
classes are skipped. This is the optional fine-grained step; the main
`run_block1.py` command does not perform it.

Outputs are written by default to
`outputs/experiments/block1/main/<experiment>/fine_grained_classification/`.
They include the final per-row vote table (`fine_grained_classification_votes.csv`),
cross-fit metrics and means, fitted parameters, the split manifest, summary
JSON, and A/B cross-fit plots. Options include `--results-root`, `--output-dir`,
`--split-seed`, `--iterations`, `--min-class-points`, `--lm-initializations`,
and `--first-lm-initializations`. If there is no complete experiment or no
repeated structure across seeds, the script records that status instead of
producing refined labels.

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
