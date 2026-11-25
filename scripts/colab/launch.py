def cpu_status(path, config):
    import json

    try:
        result = json.loads(path.read_text())
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError):
        return "unreadable"
    if not isinstance(result, dict) or result.get("config") != config:
        return "different configuration"
    if result.get("passed") is not True:
        return "failed"
    cohorts = result.get("cohorts")
    if not isinstance(cohorts, dict):
        return "incomplete"
    for name, pin in config["cohorts"].items():
        row = cohorts.get(name)
        if not isinstance(row, dict) or row.get("sha256") != pin["sha256"]:
            return "cohort mismatch"
    return "passed"


def ensure_cpu_check(workspace, study, config, action, run_cpu, report, *, wait_seconds=30):
    import json
    import time

    path = study / "harness/harness.json"
    result = cpu_status(path, config)
    if result in {"missing", "unreadable"} and wait_seconds:
        report(f"Waiting up to {wait_seconds}s for the CPU result on Drive.")
        deadline = time.monotonic() + wait_seconds
        while result in {"missing", "unreadable"} and time.monotonic() < deadline:
            time.sleep(min(5, max(0, deadline - time.monotonic())))
            result = cpu_status(path, config)
    if result == "passed":
        report(f"Verified CPU result: {path}")
        return
    if result != "missing":
        raise RuntimeError(f"CPU result {result}: {path}. Inspect notebook 1001 before training.")
    other = sorted(p.parent.parent.name[:12] for p in study.parent.glob("*/harness/harness.json"))
    if other:
        report(f"Other CPU result directories: {', '.join(other)}. Required: {study.name[:12]}.")
    attempts = sorted((study / "harness/attempts").glob("*/status.json"))
    if attempts:
        try:
            status = json.loads(attempts[-1].read_text())["status"]
        except (OSError, ValueError, KeyError, TypeError):
            status = "unreadable"
        report(f"Latest CPU attempt: {status}. See {attempts[-1]}.")
        if status != "complete":
            raise RuntimeError("Check the last output of 1001 on CPU. No training was started.")
    for dataset, pin in config["cohorts"].items():
        root = workspace / "studies/stage1-confirmatory-v1/jobs" / f"{dataset}-s17-entry-r10/prepare"
        for name in ("manifest.json", "status.json", "cohort.json", "cohort.npz"):
            source = root / pin["prepare"] / name
            if not source.is_file():
                raise FileNotFoundError(
                    f"Drive cannot see {source}. Mount the account used for 1001 and check the data folder."
                )
    if action != "ptbxl":
        raise RuntimeError(
            f"No matching CPU result at {path}. Run 1001 on CPU or wait for 1101 to finish its CPU checks. "
            "Then rerun this cell. Gas never writes the shared CPU result."
        )
    report(
        "No matching CPU result. Repeating the 1001 tests and data checks in this session before training."
    )
    run_cpu()
    result = cpu_status(path, config)
    if result != "passed":
        raise RuntimeError(f"CPU result after recovery: {result}. Check {path} and the Drive mount.")
    report(f"Recovered and verified CPU result: {path}")


def launch(action, study_id):
    import json
    import os
    import subprocess
    import sys
    from datetime import datetime, timezone
    from pathlib import Path
    from uuid import uuid4

    workspace = Path("/content/drive/MyDrive/DACN_missing_data")
    if not workspace.is_dir():
        raise FileNotFoundError(
            f"Mount the Drive account containing {workspace} before running this notebook."
        )
    root = workspace / "studies" / study_id
    folder = root / "notebook_logs"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log = folder / f"{action}-{stamp}-{uuid4().hex[:8]}.log"
    print(f"Live log: {log}", flush=True)
    module = "diffusion_imputation.experiments.generator_study"
    inspect = (
        f"import json; from {module} import protocol, identity; "
        "config = protocol(); print(json.dumps([identity(config), config]))"
    )
    digest, config = json.loads(subprocess.check_output([sys.executable, "-c", inspect], text=True))
    if config["study_id"] != study_id:
        raise ValueError("Study identifier differs from the verified source.")
    study = root / digest
    with log.open("x", buffering=1) as handle:

        def report(message):
            print(message, flush=True)
            print(message, file=handle, flush=True)

        def run(arguments, cpu=False):
            env = os.environ.copy()
            if cpu:
                env["CUDA_VISIBLE_DEVICES"] = ""
            with subprocess.Popen(
                [sys.executable, "-u", "-m", *arguments],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            ) as child:
                for line in child.stdout:
                    report(line.rstrip("\n"))
                if child.wait():
                    raise RuntimeError(f"Research job failed. See {log}")

        def run_cpu():
            run(["pytest", "-q", "tests/colab/test_generator.py"], cpu=True)
            run([module, "harness", "--workspace", str(workspace)], cpu=True)

        report(f"Required CPU result: {study / 'harness/harness.json'}")
        try:
            if action == "harness":
                run([module, action, "--workspace", str(workspace)], cpu=True)
                result = cpu_status(study / "harness/harness.json", config)
                if result != "passed":
                    raise RuntimeError(f"CPU result could not be verified on Drive: {result}.")
                report(f"Verified on Drive. Study ID: {digest[:12]}.")
                return
            ensure_cpu_check(workspace, study, config, action, run_cpu, report)
            run([module, action, "--workspace", str(workspace)])
        except (RuntimeError, OSError) as error:
            report(f"Stopped: {error}")
            raise
