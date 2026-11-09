from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import new_run, phase_status, require_colab
from .legacy.config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Legacy pilot and mechanism studies")
    parser.add_argument("phase", choices=["prepare", "checks", "train", "identify", "evaluate", "report"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--data-run", type=Path)
    parser.add_argument("--train-run", type=Path)
    parser.add_argument("--identify-run", type=Path)
    parser.add_argument("--resume-run", type=Path)
    parser.add_argument("--evaluation-run", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    require_colab()
    config = load_config(args.config, args.job)
    required = {
        "train": ["data_run"],
        "identify": ["data_run", "train_run"],
        "evaluate": ["identify_run"],
        "report": ["evaluation_run"],
    }
    for key in required.get(args.phase, []):
        if not getattr(args, key):
            parser.error(f"{args.phase} requires --{key.replace('_', '-')}")
    inputs = {
        key: str(getattr(args, key))
        for key in ("data_run", "train_run", "identify_run", "resume_run")
        if getattr(args, key)
    }
    run = new_run(args.workspace, args.phase, config, inputs)
    print(f"Run directory: {run}", flush=True)
    with phase_status(run):
        if args.phase == "prepare":
            from .data.cohorts import prepare

            prepare(config, args.workspace, run)
        elif args.phase == "checks":
            from .legacy.checks import run_checks

            run_checks(run)
        elif args.phase == "train":
            from .legacy.pipeline import train

            train(config, args.data_run, run, args.resume_run)
        elif args.phase == "identify":
            from .legacy.pipeline import identify

            identify(config, args.train_run, args.data_run, run)
        elif args.phase == "evaluate":
            from .legacy.pipeline import evaluate

            evaluate(config, args.identify_run, run)
        else:
            from .legacy.report import report

            report(args.evaluation_run, run)
    print(json.dumps({"status": "complete", "phase": args.phase, "run": str(run)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
