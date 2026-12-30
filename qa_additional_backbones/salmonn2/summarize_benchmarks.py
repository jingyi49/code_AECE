"""Compare SALMONN-2 confidence and reranking on aligned test predictions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from train_af3_head import Cache, scalar_metrics, summarize, write_json


BENCHMARKS = {"mmau": 1000, "mmsu": 5000, "qualispeech": 12964}


def read_predictions(path):
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate prediction IDs in {path}")
    return by_id


def calibration_samples(path):
    with closing(Cache(path)) as cache:
        return [(row["ftp"], int(row["correct"])) for row in cache.payloads()]


def fit_temperature(cache_dirs):
    with ThreadPoolExecutor(max_workers=2) as workers:
        shards = list(workers.map(calibration_samples, (directory / "train.sqlite" for directory in cache_dirs)))
    rows = [row for shard in shards for row in shard]
    if len(rows) != 126793:
        raise ValueError(f"Expected 126793 temperature calibration samples, got {len(rows)}")
    p, y = torch.as_tensor(rows, dtype=torch.float64).unbind(dim=1)
    z = torch.logit(p, eps=1e-6)
    log_t = torch.zeros(1, dtype=z.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.5, max_iter=100)

    def closure():
        optimizer.zero_grad()
        objective = F.binary_cross_entropy_with_logits(z / log_t.exp(), y)
        objective.backward()
        return objective

    optimizer.step(closure)
    temperature = float(log_t.detach().exp().item())
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid fitted temperature")
    return temperature


def compare(soft, probe, temperature):
    labels = [row["correct"] for row in soft]
    z = torch.logit(torch.as_tensor([row["ftp"] for row in soft], dtype=torch.float64), eps=1e-6)
    ftp_ts = (z / temperature).sigmoid()
    return {
        "n": len(soft),
        "base_accuracy": sum(labels) / len(labels),
        "ftp": summarize(soft, "ftp")["pooled"],
        "ftp_ts": scalar_metrics(labels, ftp_ts),
        "linear_probe": summarize(probe, "linear_probe_confidence")["pooled"],
        "our_method": summarize(soft, "blended_confidence", "reranked_index")["pooled"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--cache-shard", type=Path, action="append", default=[])
    parser.add_argument("--benchmarks", required=True, type=Path)
    parser.add_argument("--manifest-summary", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)

    audit = json.loads(args.manifest_summary.read_text(encoding="utf-8"))["leakage_audit"]
    overlap = set(audit["overlapping_test_ids"])
    temperature = fit_temperature([args.cache, *args.cache_shard])
    print(f"SALMONN2_FTP_TS_FITTED train=126793 temperature={temperature:.8f}", flush=True)
    report = {"ftp_temperature": temperature, "temperature_fit": "unweighted training BCE",
              "rerank_source": "stage1_last", "benchmarks": {}}
    for benchmark, count in BENCHMARKS.items():
        root = args.benchmarks / benchmark
        soft = read_predictions(root / "softgate/test_predictions.jsonl")
        probe = read_predictions(root / "linear_probe/predictions.jsonl")
        checked = ("correct", "prediction_index", "raw_prediction")
        if len(soft) != count or soft.keys() != probe.keys() or any(
            any(soft[key][field] != probe[key][field] for field in checked) for key in soft
        ):
            raise ValueError(f"Prediction mismatch for {benchmark}")
        repeated = overlap.intersection(soft)
        result = {"exact_overlap_rows": len(repeated),
                  "official": compare(list(soft.values()), list(probe.values()), temperature)}
        if repeated:
            ids = sorted(soft.keys() - repeated)
            result["excluding_exact_overlaps"] = compare(
                [soft[key] for key in ids], [probe[key] for key in ids], temperature,
            )
        report["benchmarks"][benchmark] = result
        write_json(root / "comparison.json", result)
    write_json(args.benchmarks / "summary.json", report)


if __name__ == "__main__":
    main()
