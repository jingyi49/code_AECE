"""Evaluate the confidence heads and validation-fitted fusion on cached features."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
from pathlib import Path

import torch

from train_af3_head import (
    AF3_DIM,
    AttentionAudioHead,
    Cache,
    evaluate,
    final_report,
    write_json,
    write_jsonl,
)


def evaluate_checkpoint(path, stage, cache, device, batch_questions):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") != stage:
        raise ValueError(f"Expected a Stage {stage} checkpoint at {path}")
    if checkpoint.get("hidden_dim", AF3_DIM) != cache.feature_dim:
        raise ValueError(f"Checkpoint feature width does not match {cache.path}: {path}")
    state = checkpoint["state_dict"]
    head = AttentionAudioHead(
        state["letter_embeddings"], state["selected_mean"], state["selected_std"],
        feature_dim=cache.feature_dim,
    )
    head.load_state_dict(state)
    head = head.to(device)
    print(f"AF3_SOFTGATE_EVAL stage={stage} epoch={checkpoint['epoch']} rows={len(cache.ids)}", flush=True)
    return evaluate(head, cache, device, batch_questions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="Directory containing test.sqlite")
    parser.add_argument("--checkpoints", required=True, type=Path,
                        help="Training results containing s1/last.pt, s2/best.pt, and blend.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expect-test", type=int)
    parser.add_argument("--feature-dim", default=AF3_DIM, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-questions", type=int, default=4)
    args = parser.parse_args()
    if args.output.resolve() == args.checkpoints.resolve():
        parser.error("Use a separate directory for test results")
    if min(args.batch_questions, args.feature_dim) < 1 or (args.expect_test is not None and args.expect_test < 1):
        parser.error("Batch size, feature dimension, and expected test count must be positive")
    torch.set_num_threads(4)

    blend = json.loads((args.checkpoints / "blend.json").read_text(encoding="utf-8"))
    if not isinstance(blend, dict) or any(not math.isfinite(blend[key]) for key in ("alpha", "beta")):
        raise ValueError("Missing or invalid validation-fitted fusion parameters")

    with closing(Cache(args.cache / "test.sqlite", args.feature_dim)) as cache:
        complete = cache.db.execute("SELECT value FROM metadata WHERE key='complete'").fetchone()
        if complete is None or int(complete[0]) != len(cache.ids):
            raise ValueError(f"Incomplete test cache at {cache.path}")
        if args.expect_test is not None and len(cache.ids) != args.expect_test:
            raise ValueError(f"Expected {args.expect_test} test items, found {len(cache.ids)}")
        stage1 = evaluate_checkpoint(args.checkpoints / "s1" / "last.pt", 1, cache, args.device,
                                     args.batch_questions)
        stage2 = evaluate_checkpoint(args.checkpoints / "s2" / "best.pt", 2, cache, args.device,
                                     args.batch_questions)
        report, predictions = final_report(stage1, stage2, blend)

    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "test_predictions.jsonl", predictions)
    write_json(args.output / "metrics.json", {"test": report})
    print(f"AF3_SOFTGATE_TEST_COMPLETE rows={len(predictions)} out={args.output}", flush=True)


if __name__ == "__main__":
    main()
