#!/usr/bin/env python3
"""Run Block1 experiment 059 with ProSEE's processed class-1 data."""

from _experiment_runner import run_experiments


if __name__ == "__main__":
    run_experiments(
        ["block1.json"],
        __doc__ or "Run the Block1 experiment",
    )
