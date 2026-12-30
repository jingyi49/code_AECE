"""Train and evaluate the hidden-state linear probe on cached generations."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from itertools import accumulate
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from feature_store import unpack_sample
from train_af3_head import (
    AF3_DIM,
    Cache,
    ShardedCache,
    atomic_save,
    batches,
    domain_weights,
    summarize,
    write_json,
    write_jsonl,
)


DOMAIN_MIX = {"general": .30, "speech": .35, "qualispeech": .35}
FEATURE = "first_generation_lm_input"
SCORE_KEY = "linear_probe_confidence"


def load_hidden_split(args, split, expected):
    with ExitStack() as stack:
        sources = []
        for folder in (args.cache, *args.cache_shard):
            source = Cache(folder / f"{split}.sqlite", args.feature_dim)
            stack.callback(source.close)
            sources.append(source)
        cache = ShardedCache(sources)
        count = len(cache.ids)
        if expected is not None and count != expected:
            raise ValueError(f"Expected {expected} {split} rows, found {count}")
        # Keep a single vector per question after decoding its prompt states.
        # The cached acoustic tensors are never read.
        hidden = torch.empty((count, args.feature_dim), dtype=torch.float16)
        positions = {identifier: index for index, identifier in enumerate(cache.ids)}
        rows = [None] * count
        processed = 0
        for source in sources:
            for identifier, blob in source.db.execute("SELECT id,payload FROM samples ORDER BY id"):
                sample = unpack_sample(blob)
                if sample["id"] != identifier or sample["correct"] not in (False, True):
                    raise ValueError(f"Invalid cached probe labels for {identifier}")
                prompt = sample["prompt_h"]
                if prompt.ndim != 2 or not len(prompt) or prompt.shape[1] != args.feature_dim:
                    raise ValueError(f"Invalid cached prompt shape for {identifier}")
                # The final prefill position is the LM-head input that predicts
                # the first emitted token, just as in the Qwen linear probe.
                row_index = positions[identifier]
                hidden[row_index].copy_(prompt[-1])
                row = {
                    "id": identifier,
                    "task": sample["task"],
                    "domain": sample.get("domain"),
                    "correct": int(sample["correct"]),
                }
                if split == "test":
                    row.update({
                        key: sample[key]
                        for key in ("gold_index", "prediction_index", "raw_prediction", "ftp")
                    })
                rows[row_index] = row
                processed += 1
                if processed % 5000 == 0 or processed == count:
                    print(f"PROBE_FEATURES {split} {processed}/{count}", flush=True)
        for batch in hidden.split(1024):
            if not torch.isfinite(batch).all():
                raise ValueError(f"Non-finite probe input in {split}")
    return hidden, rows


@torch.inference_mode()
def evaluate(model, features, rows, batch_size, device):
    model.eval()
    prediction_rows = []
    for indices in batches(range(len(rows)), batch_size):
        sample_features = features[indices.start:indices.stop].to(device=device, dtype=torch.float32)
        confidence = model(sample_features).sigmoid().flatten().cpu().tolist()
        prediction_rows.extend({
            **rows[i],
            SCORE_KEY: score,
        } for i, score in zip(indices, confidence))
    return summarize(prediction_rows, SCORE_KEY), prediction_rows


def train(args):
    train_h, train_rows = load_hidden_split(args, "train", args.expect_train)
    val_h, val_rows = load_hidden_split(args, "val", args.expect_val)
    if {row["id"] for row in train_rows}.intersection(row["id"] for row in val_rows):
        raise ValueError("Training and validation cache IDs overlap")
    domains = [row["domain"] for row in train_rows]
    cumulative_weights = list(accumulate(domain_weights(domains, DOMAIN_MIX)))
    labels = torch.tensor([row["correct"] for row in train_rows], dtype=torch.float32)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = nn.Linear(args.feature_dim, 1).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = max(1, int(.05 * total_steps))
    min_lr = args.lr * .05
    cached_indices = range(len(train_rows))
    history = []
    best_score, best_epoch, stale = -math.inf, None, 0
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        losses = []
        for step in range(args.steps_per_epoch):
            ids = rng.choices(cached_indices, cum_weights=cumulative_weights, k=args.batch_questions)
            hidden = train_h[ids].to(device=args.device, dtype=torch.float32)
            target = labels[ids].to(args.device)
            logits = model(hidden).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)

            update = (epoch - 1) * args.steps_per_epoch + step
            if update < warmup_steps:
                lr = args.lr * (update + 1) / warmup_steps
            else:
                progress = (update - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = min_lr + .5 * (args.lr - min_lr) * (1 + math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.step()
            losses.append(float(loss.detach()))

        validation, _ = evaluate(model, val_h, val_rows, args.eval_batch_size, args.device)
        metrics = validation["domain_macro"]
        score = metrics["correctness_accuracy"] + .5 * (metrics["auroc"] or 0.) - .5 * metrics["ece"]
        history.append({
            "epoch": epoch, "seconds": time.monotonic() - started,
            "loss": sum(losses) / len(losses), "selection_score": score, "validation": validation,
        })
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            checkpoint = {
                "state_dict": model.state_dict(), "epoch": epoch, "input_feature": FEATURE,
                "hidden_dim": args.feature_dim,
            }
            atomic_save(args.output / "best.pt", lambda path: torch.save(checkpoint, path))
        else:
            stale += 1
        write_json(args.output / "history.json", history)
        print(f"PROBE_EPOCH_COMPLETE {epoch} score={score:.6f} "
              f"accuracy={metrics['correctness_accuracy']:.6f} auroc={metrics['auroc']}", flush=True)
        if stale >= args.patience:
            break
    write_json(args.output / "training.json", {
        "best_epoch": best_epoch, "input_feature": FEATURE, "hidden_dim": args.feature_dim,
        "domain_mix": DOMAIN_MIX, "train_n": len(train_rows), "validation_n": len(val_rows),
        "seed": args.seed, "steps_per_epoch": args.steps_per_epoch, "batch_questions": args.batch_questions,
        "epochs": len(history), "lr": args.lr, "patience": args.patience,
    })
    print(f"AF3_LINEAR_PROBE_TRAIN_COMPLETE best_epoch={best_epoch}", flush=True)


def test(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["input_feature"] != FEATURE:
        raise ValueError("Checkpoint input does not match the first-generation-token linear probe")
    if checkpoint.get("hidden_dim", AF3_DIM) != args.feature_dim:
        raise ValueError("Probe checkpoint feature width does not match the requested cache width")
    model = nn.Linear(args.feature_dim, 1)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(args.device).eval()
    hidden, rows = load_hidden_split(args, "test", args.expect_test)
    report, predictions = evaluate(model, hidden, rows, args.eval_batch_size, args.device)
    write_jsonl(args.output / "predictions.jsonl", predictions)
    write_json(args.output / "metrics.json", {"test": report})
    print(f"AF3_LINEAR_PROBE_TEST_COMPLETE n={len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "test"):
        command = commands.add_parser(name)
        command.add_argument("--cache", type=Path, required=True, help="Directory with split SQLite files")
        command.add_argument("--cache-shard", type=Path, action="append", default=[])
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="cpu")
        command.add_argument("--feature-dim", default=AF3_DIM, type=int)
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--eval-batch-size", type=int, default=256)
        if name == "train":
            command.add_argument("--expect-train", type=int, default=126793)
            command.add_argument("--expect-val", type=int, default=8000)
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--lr", type=float, default=3e-4)
            command.add_argument("--epochs", type=int, default=8)
            command.add_argument("--patience", type=int, default=4)
            command.add_argument("--steps-per-epoch", type=int, default=3000)
            command.add_argument("--batch-questions", type=int, default=8)
        else:
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--expect-test", type=int)
    args = parser.parse_args()
    if min(args.threads, args.eval_batch_size, args.feature_dim) < 1:
        parser.error("Threads, evaluation batch size, and feature dimension must be positive")
    if args.command == "train":
        if min(args.expect_train, args.expect_val, args.epochs, args.patience,
               args.steps_per_epoch, args.batch_questions) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("Training sizes, epochs, patience, steps, batch size, and learning rate must be positive")
        if (args.output / "training.json").exists():
            parser.error(f"Probe training is already complete in {args.output}")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "train":
        train(args)
    else:
        test(args)


if __name__ == "__main__":
    main()
