"""Summarize the official MMSU predictions on the 4,945 metadata IDs."""

import argparse
import json
from pathlib import Path

from summarize_benchmarks import BENCHMARKS, compare, read_predictions
from train_af3_head import write_json


MATCHED_COUNT = 4945


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--manifest-summary", required=True, type=Path)
    args = parser.parse_args()

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    if not isinstance(metadata, list) or len(metadata) != MATCHED_COUNT:
        raise ValueError(f"Expected {MATCHED_COUNT} MMSU metadata rows in {args.metadata}")
    raw_ids = [row["id"] for row in metadata]
    if any(not isinstance(identifier, str) or not identifier for identifier in raw_ids):
        raise ValueError(f"Invalid MMSU metadata ID in {args.metadata}")
    matched_ids = {f"mmsu_{identifier}" for identifier in raw_ids}
    if len(matched_ids) != MATCHED_COUNT:
        raise ValueError(f"Duplicate MMSU metadata IDs in {args.metadata}")

    root = args.benchmarks / "mmsu"
    soft = read_predictions(root / "softgate/test_predictions.jsonl")
    probe = read_predictions(root / "linear_probe/predictions.jsonl")
    official_count = BENCHMARKS["mmsu"]
    if len(soft) != official_count or soft.keys() != probe.keys():
        raise ValueError(f"Expected {official_count} aligned official MMSU predictions")
    missing = matched_ids - soft.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} exact MMSU IDs, including {sorted(missing)[0]}")

    identifiers = sorted(matched_ids)
    checked = ("correct", "prediction_index", "raw_prediction")
    for identifier in identifiers:
        if any(soft[identifier][field] != probe[identifier][field] for field in checked):
            raise ValueError(f"Prediction mismatch for {identifier}")

    summary = json.loads((args.benchmarks / "summary.json").read_text(encoding="utf-8"))
    audit = json.loads(args.manifest_summary.read_text(encoding="utf-8"))["leakage_audit"]
    overlapping = matched_ids.intersection(audit["overlapping_test_ids"])
    temperature = summary["ftp_temperature"]
    result = {
        "metadata": str(args.metadata),
        "source_prediction_count": official_count,
        "label_source": "official MMSU evaluation manifest",
        "ftp_temperature": temperature,
        "exact_overlap_rows": len(overlapping),
        "matched": compare([soft[key] for key in identifiers], [probe[key] for key in identifiers], temperature),
    }
    write_json(root / "comparison_matched_4945.json", result)
    print(f"QWEN3_MMSU_MATCHED_COMPLETE count={len(identifiers)} exact_audio_overlaps={len(overlapping)}", flush=True)


if __name__ == "__main__":
    main()
