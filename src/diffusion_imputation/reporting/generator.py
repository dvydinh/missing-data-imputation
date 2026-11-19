"""Compact validation evidence, excluding waveforms, patient identifiers and model weights."""

import csv
from zipfile import ZIP_DEFLATED, ZipFile

from ..evaluation.gates import CASES


def export_gate(folder, result):
    path = folder / "ladder.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "method",
                "case",
                "records",
                "draws",
                "fair_crps",
                "reference",
                "difference",
                "paired_record_se",
                "kept_at_step",
            ]
        )
        for method, means in result["fair_crps"].items():
            rung = result["ladder"].get(method, {})
            for case in CASES:
                pair = rung.get("paired", {}).get(case, {})
                writer.writerow(
                    [
                        method,
                        case + "-50",
                        result["records"],
                        result["draws"] if method in result["checkpoints"] else 1,
                        means[case],
                        rung.get("against"),
                        pair.get("difference"),
                        pair.get("paired_record_se"),
                        rung.get("kept"),
                    ]
                )
    destination = folder / f"g1_{result['dataset']}.zip"
    files = [path, folder / "g1.json", folder / "throughput.json", folder / "wiring.json"]
    files.extend(folder / method / f"{case}.json" for method in result["fair_crps"] for case in CASES)
    files.extend(folder.glob("R*/history.json"))
    files.extend(folder.glob("R*/anchor.json"))
    with ZipFile(destination.with_suffix(".tmp"), "w", compression=ZIP_DEFLATED) as bundle:
        for file in files:
            bundle.write(file, file.relative_to(folder))
    destination.with_suffix(".tmp").replace(destination)
    print(f"Validation bundle: {destination}", flush=True)
