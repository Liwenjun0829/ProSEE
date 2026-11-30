# XGBoost split trace (3.2.0)

`run_block1_reproducibility.py --trace-first-candidate-splits` writes every valid
CPU `hist` split candidate evaluated for grid candidate 00 to
`candidate_00_split_candidates.csv`. This requires the XGBoost 3.2.0 library
built with `xgboost_3_2_0_split_trace.patch`; the normal release binary ignores
the tracing environment variables.

The patch only reads and prints values immediately before the existing
`SplitEntry::Update` call. It records tree round, node, feature, histogram bin,
direction, threshold, loss change, left/right gradient and Hessian sums, and
parent gain. It does not change candidate ordering or the split update.

## Build a diagnostic library

Fetch the matching source and apply the patch:

```text
git clone --recursive --branch v3.2.0 https://github.com/dmlc/xgboost.git xgboost-3.2.0
cd xgboost-3.2.0
git apply /path/to/xgboost_3_2_0_split_trace.patch
```

Linux build:

```text
cmake -S . -B build -DUSE_CUDA=OFF -DUSE_OPENMP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target xgboost -j 2
```

Windows x64 build (run from a Visual Studio developer shell):

```text
cmake -S . -B build -A x64 -DUSE_CUDA=OFF -DUSE_OPENMP=ON
cmake --build build --config Release --target xgboost
```

Copy the built `libxgboost.so` (Linux) or `xgboost.dll` (Windows) into a
temporary Python package overlay at `xgboost/lib/`, alongside a copy of the
installed Python `xgboost` package. Put the overlay's parent directory first
on `PYTHONPATH`; this keeps the normal environment untouched while making the
Python wrapper load the diagnostic library.

Run with `--trace-first-candidate-splits`. The output CSV includes a header and
one row per valid candidate split. Compare traces from local and server runs by
`tree_round,node_id,feature_id,bin_id,direction` to find the first differing
threshold, gain, or gradient/Hessian value. Candidate 00 is traced because it
was the first model to diverge in the prior comparison; the remaining grid and
OOF processing still run normally.
