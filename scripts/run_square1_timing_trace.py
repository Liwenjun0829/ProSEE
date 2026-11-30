#!/usr/bin/env python3
"""Run Square1 seed 1525 and record per-candidate Mode 5 fit timing."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = Path("/tmp/prosee_square1_seed008_timing")


def use_project_environment() -> None:
    """Restart in ProSEE's py39 environment when ranking extras are missing."""
    try:
        import joblib  # noqa: F401
    except ImportError:
        env_python = Path("/home/lwj/miniconda3/envs/py39/bin/python")
        if env_python.exists() and Path(sys.executable).resolve() != env_python:
            os.execv(
                str(env_python),
                [str(env_python), str(Path(__file__).resolve()), *sys.argv[1:]],
            )
        raise SystemExit(
            "joblib is unavailable. Use ProSEE's py39 environment or install "
            "the ranking extras listed in README.md."
        )


def main() -> None:
    use_project_environment()
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from prosee.symbolic.core import formula_discovery_pipeline as pipeline

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    config = json.loads(
        (PROJECT_ROOT / "configs/experiments/square1.json").read_text(
            encoding="utf-8"
        )
    )
    # seed 1525 is the eighth seed in the archived Square1 range 1518–1527.
    config["seed"] = 1525
    config["output"]["directory"] = str(RUN_ROOT / "results")
    config_path = RUN_ROOT / "square1_seed008.json"
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    trace_path = RUN_ROOT / "candidate_fit_timing.jsonl"
    original = pipeline._run_mode5_callable_with_watchdog

    def timed(callable_obj, args, kwargs, timeout):
        candidate = args[0] if args else {}
        started = time.monotonic()
        record = {
            "candidate_id": candidate.get("id") if isinstance(candidate, dict) else None,
            "source_formula_id": (
                candidate.get("source_formula_id")
                if isinstance(candidate, dict) else None
            ),
            "expression": (
                candidate.get("readable_expression")
                if isinstance(candidate, dict) else None
            ),
            "timeout_seconds_remaining": timeout,
            "start_monotonic": started,
            "start_wall_time": time.time(),
        }
        try:
            result = original(callable_obj, args, kwargs, timeout)
            record["status"] = "completed"
            return result
        except BaseException as exc:
            record["status"] = "error"
            record["error"] = repr(exc)
            raise
        finally:
            record["end_monotonic"] = time.monotonic()
            record["end_wall_time"] = time.time()
            record["elapsed_seconds"] = record["end_monotonic"] - started
            with trace_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    pipeline._run_mode5_callable_with_watchdog = timed
    pipeline.run_mode4_paper_experiment(
        config_path,
        n_jobs=24,
        serial_lm=False,
        experiment_mode=5,
        retrain_interval=5,
        seed_count=1,
        target_iterations=40,
    )


if __name__ == "__main__":
    main()
