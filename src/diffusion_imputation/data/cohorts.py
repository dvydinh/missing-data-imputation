from __future__ import annotations

import json
import shutil
import time
import urllib.request
import zipfile
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import ContentTooShortError, HTTPError, URLError
from uuid import uuid4

import numpy as np
import pandas as pd

from ..common import file_hash, write_json

PTB_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
PTB_S3_URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/"
GAS_URL = "https://archive.ics.uci.edu/static/public/322/gas+sensor+array+under+dynamic+gas+mixtures.zip"
SPLITS = ("train", "validation", "calibration", "test")


def _download_once(url: str, destination: Path, expected_sha256: str | None) -> None:
    partial = destination.with_name(f"{destination.name}.{uuid4().hex}.part")
    request = urllib.request.Request(url, headers={"User-Agent": "diffusion-imputation/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
            expected_bytes = response.headers.get("Content-Length")
            total_bytes = int(expected_bytes) if expected_bytes else None
            started = last_report = time.monotonic()
            while block := response.read(1024 * 1024):
                handle.write(block)
                now = time.monotonic()
                if now - last_report >= 15:
                    downloaded = handle.tell() / 1e6
                    total = f"/{total_bytes / 1e6:.1f}" if total_bytes else ""
                    print(
                        f"Downloading {destination.name}: {downloaded:.1f}{total} MB; "
                        f"elapsed {now - started:.0f}s",
                        flush=True,
                    )
                    last_report = now
            if expected_bytes and handle.tell() != int(expected_bytes):
                raise ContentTooShortError(f"Truncated download: {destination.name}", None)
        if expected_sha256 and file_hash(partial) != expected_sha256:
            raise ValueError(f"Source checksum mismatch: {destination.name}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def download(
    url: str,
    destination: Path,
    expected_sha256: str | None = None,
    *,
    fallback_url: str | None = None,
) -> Path:
    if destination.exists():
        if expected_sha256 and file_hash(destination) != expected_sha256:
            raise ValueError(f"Source checksum mismatch: {destination.name}")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    urls = [url, fallback_url] if fallback_url else [url]
    errors = {}
    for attempt in range(3):
        retry_urls = []
        for candidate in urls:
            try:
                _download_once(candidate, destination, expected_sha256)
                return destination
            except HTTPError as error:
                errors[candidate] = str(error)
                print(
                    f"Download attempt {attempt + 1}/3 failed for {destination.name}: {error}",
                    flush=True,
                )
                error.close()
                if error.code in {408, 429} or 500 <= error.code < 600:
                    retry_urls.append(candidate)
            except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
                errors[candidate] = str(error)
                print(
                    f"Download attempt {attempt + 1}/3 failed for {destination.name}: {error}",
                    flush=True,
                )
                retry_urls.append(candidate)
        if not retry_urls or attempt == 2:
            break
        time.sleep(2**attempt)
        urls = retry_urls
    details = "\n".join(f"{candidate}: {message}" for candidate, message in errors.items())
    raise RuntimeError(f"Failed to download {destination.name}.\n{details}")


def _download_ptbxl(name: str, raw: Path, expected_sha256: str | None = None) -> Path:
    return download(PTB_S3_URL + name, raw / name, expected_sha256, fallback_url=PTB_URL + name)


def controlled_records(rng, shape, distribution, time_rho):
    size = shape[0]
    x = np.sqrt(0.7) * rng.normal(size=(size, 1, shape[-1])) + np.sqrt(0.3) * rng.normal(size=shape)
    if not -1 < time_rho < 1:
        raise ValueError("AR(1) requires an absolute correlation below one.")
    if time_rho:
        innovation = np.sqrt(1 - time_rho**2)
        for t in range(1, shape[-1]):
            x[..., t] = time_rho * x[..., t - 1] + innovation * x[..., t]
    if distribution == "mixture":
        x += rng.choice([-1.0, 1.0], size=(size, 1, 1)) * np.linspace(-1, 1, shape[1])[None, :, None]
    elif distribution == "student_t":
        x /= np.sqrt(rng.chisquare(5, size=(size, 1, 1)) / 5)
    elif distribution != "gaussian":
        raise ValueError("Unknown controlled distribution")
    return x.astype(np.float32)


def controlled(config: dict):
    print(f"Generating controlled {config['distribution']} cohorts.", flush=True)
    rng = np.random.default_rng(config["data_seed"])
    result, groups = {}, {}
    for split, multiplier in zip(SPLITS, [8, 2, 2, 2]):
        size = max(32, (config["cohort_limit"] or 4096) * multiplier // 8)
        shape = (size, config["channels"], config["length"])
        result[split] = controlled_records(rng, shape, config["distribution"], config.get("time_rho", 0.0))
        groups[split] = np.asarray([f"{split}-{i}" for i in range(size)])
        print(f"Controlled {split}: {size} records generated.", flush=True)
    return result, groups, {"source_kind": "controlled_simulation", "distribution": config["distribution"]}


def ptbxl(config: dict, raw: Path):
    import wfdb

    print("PTB-XL: loading source checksums and record metadata.", flush=True)
    checksums_path = _download_ptbxl("SHA256SUMS.txt", raw)
    checksums = {}
    for line in checksums_path.read_text().splitlines():
        pieces = line.split(maxsplit=1)
        if len(pieces) == 2:
            checksums[pieces[1].strip().lstrip("*").removeprefix("./")] = pieces[0]
    name = "ptbxl_database.csv"
    table = pd.read_csv(_download_ptbxl(name, raw, checksums[name]))
    folds_by_split = {"train": set(range(1, 8)), "validation": {8}, "calibration": {9}, "test": {10}}
    output, groups, exclusions = {}, {}, {}
    for split, folds in folds_by_split.items():
        rows = table[table["strat_fold"].isin(folds)].sort_values("ecg_id")
        if config["cohort_limit"]:
            limit = config["cohort_limit"] if split == "train" else max(64, config["cohort_limit"] // 4)
            rows = rows.sample(n=min(limit, len(rows)), random_state=config["data_seed"]).sort_values(
                "ecg_id"
            )
        records, identifiers, rejected = [], [], []
        started = last_report = time.monotonic()
        print(f"PTB-XL {split}: preparing {len(rows)} records.", flush=True)
        for index, row in enumerate(rows.itertuples(), start=1):
            relative = str(row.filename_lr)
            now = time.monotonic()
            if index == 1 or index % 25 == 0 or now - last_report >= 15:
                print(
                    f"PTB-XL {split}: processed {index - 1}/{len(rows)}; "
                    f"accepted {len(records)}; excluded {len(rejected)}; "
                    f"elapsed {now - started:.0f}s; next {relative}",
                    flush=True,
                )
                last_report = now
            for suffix in (".hea", ".dat"):
                name = relative + suffix
                if name not in checksums:
                    raise ValueError(f"Published PTB-XL checksum unavailable: {name}")
                _download_ptbxl(name, raw, checksums[name])
            signal, _ = wfdb.rdsamp(str(raw / relative))
            if signal.shape != (1000, 12) or not np.isfinite(signal).all():
                rejected.append({"ecg_id": int(row.ecg_id), "reason": "nonfinite_or_shape"})
                continue
            if np.any(np.std(signal, axis=0) < 1e-8):
                rejected.append({"ecg_id": int(row.ecg_id), "reason": "flat_channel"})
                continue
            records.append(signal.T[:, : config["length"]].astype(np.float32))
            identifiers.append(str(row.patient_id))
        if not records:
            raise RuntimeError(f"No verified PTB-XL records in {split}")
        print(
            f"PTB-XL {split}: processed {len(rows)}/{len(rows)}; "
            f"accepted {len(records)}; excluded {len(rejected)}; "
            f"elapsed {time.monotonic() - started:.0f}s.",
            flush=True,
        )
        output[split], groups[split], exclusions[split] = np.stack(records), np.asarray(identifiers), rejected
    return (
        output,
        groups,
        {
            "source_kind": "measured",
            "url": PTB_URL,
            "version": "1.0.3",
            "folds": {k: sorted(v) for k, v in folds_by_split.items()},
            "exclusions": exclusions,
            "clinical_labels_used": False,
            "quality_scope": "finite nonflat measurements; not artifact-free physiology",
        },
    )


def gas(config: dict, raw: Path):
    print("Gas: preparing source archive and measurement files.", flush=True)
    archive = download(GAS_URL, raw / "gas_mixtures.zip")
    with zipfile.ZipFile(archive) as handle:
        for entry in handle.infolist():
            if Path(entry.filename).name not in {"ethylene_methane.txt", "ethylene_CO.txt"}:
                continue
            destination = raw / Path(entry.filename).name
            if not destination.exists() or destination.stat().st_size != entry.file_size:
                print(f"Gas: extracting {destination.name} ({entry.file_size / 1e6:.1f} MB).", flush=True)
                temporary = destination.with_name(f"{destination.name}.{uuid4().hex}.part")
                try:
                    with handle.open(entry) as source, temporary.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
    files = [raw / name for name in ("ethylene_methane.txt", "ethylene_CO.txt")]
    if not all(path.exists() for path in files):
        raise RuntimeError("The UCI archive does not contain the documented gas-mixture files")
    output, groups = {s: [] for s in SPLITS}, {s: [] for s in SPLITS}
    exclusions = {s: 0 for s in SPLITS}
    for file_index, path in enumerate(files):
        print(f"Gas: reading {path.name} ({path.stat().st_size / 1e6:.1f} MB).", flush=True)
        frame = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None, dtype=np.float32)
        print(f"Gas: read {len(frame)} rows from {path.name}.", flush=True)
        if frame.shape[1] != 19:
            raise ValueError(f"Expected time, two gas setpoints and 16 sensors: {path.name}")
        values = frame.iloc[:, 3:].to_numpy()
        cuts = [0, int(0.60 * len(values)), int(0.75 * len(values)), int(0.875 * len(values)), len(values)]
        length = config["length"]
        for index, split in enumerate(SPLITS):
            begin, end = cuts[index] + (length if index else 0), cuts[index + 1]
            starts = np.arange(begin, end - length + 1, length)
            limit = config["cohort_limit"]
            if limit and len(starts):
                per_file = (limit if split == "train" else max(64, limit // 4)) // len(files)
                rng = np.random.default_rng(config["data_seed"] + 100 * file_index + index)
                starts = np.sort(rng.choice(starts, min(len(starts), per_file), replace=False))
            print(f"Gas {path.stem} / {split}: checking {len(starts)} windows.", flush=True)
            for start in starts:
                window = values[start : start + length].T
                if not np.isfinite(window).all() or np.any(window.std(axis=1) < 1e-8):
                    exclusions[split] += 1
                    continue
                output[split].append(window.copy())
                groups[split].append(f"{split}-{path.stem}-block-{start // (100 * 60 * 5)}")
            print(
                f"Gas {split}: accepted {len(output[split])} windows; excluded {exclusions[split]} so far.",
                flush=True,
            )
    return (
        {s: np.stack(v).astype(np.float32) for s, v in output.items()},
        {s: np.asarray(v) for s, v in groups.items()},
        {
            "source_kind": "measured",
            "url": GAS_URL,
            "archive_sha256": file_hash(archive),
            "exclusions": exclusions,
            "split": "chronological before nonoverlapping windows",
            "guard_samples": config["length"],
            "setpoints_used": False,
        },
    )


def prepare(config: dict, workspace: Path, run: Path):
    started = time.monotonic()
    print(f"Preparing {config['dataset']} cohorts for {config['job_id']}.", flush=True)
    raw = workspace / "data" / "raw" / config["dataset"]
    raw.mkdir(parents=True, exist_ok=True)
    loaders = {
        "controlled": lambda: controlled(config),
        "ptbxl": lambda: ptbxl(config, raw),
        "gas": lambda: gas(config, raw),
    }
    arrays, groups, metadata = loaders[config["dataset"]]()
    print("Checking cohort shapes, finite values and group separation.", flush=True)
    for split, values in arrays.items():
        if (
            not len(values)
            or values.shape[1:] != (config["channels"], config["length"])
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid complete records in {split}")
    for left in SPLITS:
        for right in SPLITS:
            if left != right and set(groups[left]) & set(groups[right]):
                raise ValueError(f"Group leakage between {left} and {right}")
    print("Fitting normalization on the training cohort.", flush=True)
    mean = arrays["train"].mean(axis=(0, 2), keepdims=True)
    scale = arrays["train"].std(axis=(0, 2), keepdims=True).clip(1e-6)
    payload = {s: ((arrays[s] - mean) / scale).astype(np.float32) for s in SPLITS}
    payload.update({f"{s}_groups": groups[s] for s in SPLITS})
    payload.update(mean=mean, scale=scale)
    print(f"Writing compressed cohorts to {run / 'cohort.npz'}.", flush=True)
    np.savez_compressed(run / "cohort.npz", **payload)
    print("Computing the cohort checksum and writing metadata.", flush=True)
    metadata.update(
        counts={s: len(arrays[s]) for s in SPLITS},
        shape=list(arrays["train"].shape[1:]),
        cohort_sha256=file_hash(run / "cohort.npz"),
        complete_values_verified=True,
        normalization_fit="train_only",
        config=config,
    )
    write_json(run / "cohort.json", metadata)
    print(f"Cohorts prepared in {time.monotonic() - started:.1f}s: {metadata['counts']}", flush=True)
    return metadata


def load_cohort(run: Path):
    metadata = json.loads((run / "cohort.json").read_text())
    if file_hash(run / "cohort.npz") != metadata["cohort_sha256"]:
        raise ValueError("Cohort hash mismatch")
    with np.load(run / "cohort.npz", allow_pickle=False) as values:
        arrays = {name: values[name] for name in values.files}
    return arrays, metadata
