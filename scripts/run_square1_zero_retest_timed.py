#!/usr/bin/env python3
"""Repeat the latest Square1 Mode 5 seed and time every watchdog-limited fit.

The run is isolated under results/experiments/square1/main/zero_retest_timed
and writes one JSON object per timed candidate call to timed_zero_fits.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = PROJECT_ROOT / "src" / "prosee" / "symbolic" / "core"
for candidate in (CORE_ROOT, CORE_ROOT / "structure_screen", PROJECT_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import formula_discovery_pipeline as pipeline  # noqa: E402


DEFAULT_CONFIG = (
    PROJECT_ROOT / "results/experiments/square1/main/experiment_013/"
    "configs/seed_001_config.json"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "results/experiments/square1/main/zero_retest_timed"


def _jsonable(value: Any) -> Any:
    try:
        return pipeline._json_value(value)
    except Exception:
        return repr(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target-iterations", type=int, default=40)
    args = parser.parse_args()

    source_config_path = args.config.resolve()
    if not source_config_path.is_file():
        parser.error(f"Source seed config does not exist: {source_config_path}")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    timing_path = output_root / "timed_zero_fits.jsonl"
    run_config_path = output_root / "square1_zero_retest_config.json"
    run_config = json.loads(source_config_path.read_text(encoding="utf-8"))
    run_config["seed"] = 1518
    run_config.setdefault("mode2", {})["max_iterations"] = int(args.target_iterations)
    run_config["output"] = {
        **run_config.get("output", {}),
        "directory": str(output_root / "experiment_runs"),
    }
    run_config["memory_guard"] = {
        **run_config.get("memory_guard", {}),
        "enabled": True,
    }
    run_config_path.write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "source_config": str(source_config_path),
        "run_config": str(run_config_path),
        "timing_jsonl": str(timing_path),
        "output_root": str(output_root),
        "seed": 1518,
        "target_iterations": int(args.target_iterations),
        "constant_test_timeout_seconds": float(
            run_config.get("mode5_constant_test_timeout_seconds", 600)
        ),
        "timing_semantics": (
            "timeout_seconds is remaining shared source-formula budget at each "
            "candidate start; elapsed_seconds is that candidate's wall time"
        ),
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    original_watchdog = pipeline._run_mode5_callable_with_watchdog

    def timed_watchdog(callable_obj, call_args, kwargs, timeout,
                       memory_guard=None):
        started = time.monotonic()
        candidate = call_args[0] if call_args and isinstance(call_args[0], dict) else {}
        record = {
            "event": "candidate_started",
            "wall_start_epoch_seconds": time.time(),
            "candidate_id": candidate.get("id"),
            "source_formula_id": candidate.get("source_formula_id"),
            "source_expression": candidate.get("source_expression"),
            "deadline_remaining_seconds_at_start": (
                None if timeout is None else float(timeout)
            ),
        }
        with timing_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            result = original_watchdog(
                callable_obj, call_args, kwargs, timeout, memory_guard
            )
        except BaseException as exc:
            record.update(
                event="candidate_finished",
                wall_end_epoch_seconds=time.time(),
                elapsed_seconds=time.monotonic() - started,
                status=("timeout" if isinstance(exc, TimeoutError) else
                        "memory_abort" if isinstance(exc, pipeline.MemoryPressureAbort)
                        else "error"),
                exception=f"{type(exc).__name__}: {exc}",
            )
            with timing_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            raise
        row = result[1] if isinstance(result, tuple) and len(result) > 1 else result
        record.update(
            event="candidate_finished",
            wall_end_epoch_seconds=time.time(),
            elapsed_seconds=time.monotonic() - started,
            status="completed",
            formula_id=(row.get("formula_id") if isinstance(row, dict) else None),
            converged=(row.get("converged") if isinstance(row, dict) else None),
            r2=(row.get("r2") if isinstance(row, dict) else None),
            validation_r2=(row.get("validation_r2") if isinstance(row, dict) else None),
        )
        with timing_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return result

    pipeline._run_mode5_callable_with_watchdog = timed_watchdog
    try:
        result = pipeline.run_mode4_paper_experiment(
            run_config_path,
            n_jobs=24,
            serial_lm=False,
            experiment_mode=5,
            retrain_interval=int(run_config.get("mode5_retrain_interval", 5)),
            seed_count=1,
            target_iterations=int(args.target_iterations),
        )
    finally:
        pipeline._run_mode5_callable_with_watchdog = original_watchdog

    (output_root / "run_summary.json").write_text(
        json.dumps(_jsonable(result), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps({
        "timing_jsonl": str(timing_path),
        "manifest": str(output_root / "run_manifest.json"),
        "summary": str(output_root / "run_summary.json"),
        "experiment_directory": result.get("experiment_directory"),
        "seed_status": (result.get("per_seed") or [{}])[0].get("status"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
