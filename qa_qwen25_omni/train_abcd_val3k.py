"""Train the selected frozen-backbone HLAE head with bounded-memory SQLite caches.

Stage 1: original generated-prediction BCE + all-candidate CE (lambda=1).
Stage 2: same loss, fixed TRAIN-only difficulty sampling, no label supplements.
This program never opens test caches. See evaluate_head.py for final OOD tests.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import importlib.util
import io
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import sqlite3
import sys
import threading
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


NORMALIZERS = ("selected_mean", "selected_std", "top4_mean", "top4_std")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def atomic_save(obj, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temp)
    temp.replace(path)


class FeatureCache:
    """Random access using only IDs and SQLite handles resident in memory."""

    def __init__(self, directory, limit=None, manifest=None, id_allowlist=None):
        self.directory = Path(directory).resolve()
        self.files = sorted(self.directory.glob("features-*-of-*.sqlite"))
        if not self.files:
            raise FileNotFoundError(f"No completed SQLite features in {self.directory}")
        matches = [re.fullmatch(r"features-(\d+)-of-(\d+)\.sqlite", p.name) for p in self.files]
        total = int(matches[0][2])
        if any(int(m[2]) != total for m in matches) or {int(m[1]) for m in matches} != set(range(total)):
            raise ValueError("Cache must contain every shard before training/evaluation")
        self.dbs, refs, self.metadata = [], {}, []
        for path in self.files:
            db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA cache_size=-2048")
            self.dbs.append(db)
            metadata = dict(db.execute("SELECT key,value FROM metadata"))
            if json.loads(metadata.get("complete", "false")) is not True:
                raise ValueError(f"Incomplete feature shard: {path}")
            actual_count = db.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
            if actual_count != int(json.loads(metadata["expected_records"])) or actual_count != int(json.loads(metadata["records"])):
                raise ValueError(f"Feature shard count mismatch: {path}")
            if int(json.loads(metadata["num_shards"])) != total or int(json.loads(metadata["shard_index"])) != int(re.fullmatch(r"features-(\d+)-of-(\d+)\.sqlite", path.name)[1]):
                raise ValueError(f"Feature shard metadata mismatch: {path}")
            self.metadata.append({"file": path.name, "metadata": metadata})
            if manifest is None:
                for key, identifier in db.execute("SELECT key,id FROM samples"):
                    if identifier in refs:
                        raise ValueError(f"Duplicate question ID: {identifier}")
                    if key != hashlib.sha256(identifier.encode()).hexdigest():
                        raise ValueError(f"Incorrect cache key: {identifier}")
                    refs[identifier] = (len(self.dbs) - 1, key)
        if manifest is not None:
            manifest = Path(manifest).resolve()
            expected_hashes = {json.loads(item["metadata"]["manifest_sha256"]) for item in self.metadata}
            if expected_hashes != {sha256(manifest)}:
                raise ValueError("Manifest identity differs from feature cache")
            shard_counts = Counter()
            with manifest.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    identifier = json.loads(line)["id"]
                    key = hashlib.sha256(identifier.encode()).hexdigest()
                    shard = int(key, 16) % total
                    if identifier in refs:
                        raise ValueError(f"Duplicate manifest question ID: {identifier}")
                    refs[identifier] = (shard, key)
                    shard_counts[shard] += 1
            expected_counts = {int(json.loads(item["metadata"]["shard_index"])):
                               int(json.loads(item["metadata"]["expected_records"]))
                               for item in self.metadata}
            if dict(shard_counts) != expected_counts:
                raise ValueError(f"Manifest/cache shard counts differ: {dict(shard_counts)} != {expected_counts}")
        self.ids = sorted(refs)
        self.unfiltered_records = len(self.ids)
        self.id_allowlist = None
        if id_allowlist is not None:
            id_allowlist = Path(id_allowlist).resolve()
            allowed = [line.strip() for line in id_allowlist.read_text(encoding="utf-8").splitlines()
                       if line.strip()]
            if len(allowed) != len(set(allowed)):
                raise ValueError(f"Duplicate IDs in allowlist: {id_allowlist}")
            missing = set(allowed) - refs.keys()
            if missing:
                raise ValueError(f"Allowlist contains {len(missing)} IDs absent from cache; first={next(iter(missing))}")
            self.ids = sorted(allowed)
            self.id_allowlist = str(id_allowlist)
        if len({m["metadata"]["manifest_sha256"] for m in self.metadata}) != 1:
            raise ValueError("Feature shards use different manifests")
        if limit:
            self.ids = self.ids[:limit]
        self.refs = {identifier: refs[identifier] for identifier in self.ids}
        if not self.ids:
            raise ValueError(f"Empty feature cache: {self.directory}")
        self.identity = hashlib.sha256(json.dumps({"metadata": self.metadata, "ids": self.ids}, sort_keys=True).encode()).hexdigest()

    def __len__(self):
        return len(self.ids)

    def get(self, identifier, connections=None):
        db, key = self.refs[identifier]
        connection = self.dbs[db] if connections is None else connections[db]
        payload = connection.execute("SELECT payload FROM samples WHERE key=?", (key,)).fetchone()
        if payload is None:
            raise KeyError(identifier)
        row = torch.load(io.BytesIO(payload[0]), map_location="cpu", weights_only=False)
        if row["id"] != identifier:
            raise ValueError("Feature cache identity mismatch")
        return row

    def __iter__(self):
        for identifier in self.ids:
            yield self.get(identifier)

    def close(self):
        for db in self.dbs:
            db.close()


class BatchReader:
    """Load the next batch on CPU while the current batch is on the GPU."""

    def __init__(self, cache, workers):
        self.cache = cache
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        self.local = threading.local()
        self.connections = []
        self.connection_lock = threading.Lock()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        for connection in self.connections:
            connection.close()

    def read(self, identifier):
        if not hasattr(self.local, "connections"):
            self.local.connections = {}
        connections = self.local.connections
        shard, _ = self.cache.refs[identifier]
        if shard not in connections:
            path = self.cache.files[shard]
            # A connection is queried only by its worker and closed after shutdown.
            connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
            connection.execute("PRAGMA cache_size=-128")
            connections[shard] = connection
            with self.connection_lock:
                self.connections.append(connection)
        return self.cache.get(identifier, connections)

    def batches(self, requests):
        """Return rows in request order with at most one future batch pending."""
        if self.pool is None:
            for identifiers, state in requests:
                yield identifiers, state, [self.cache.get(identifier) for identifier in identifiers]
            return

        def submit(identifiers, state):
            return identifiers, state, [self.pool.submit(self.read, identifier) for identifier in identifiers]

        requests = iter(requests)
        first = next(requests, None)
        if first is None:
            return
        pending = submit(*first)
        for request in requests:
            identifiers, state, futures = pending
            rows = [future.result() for future in futures]
            pending = submit(*request)
            yield identifiers, state, rows
        identifiers, state, futures = pending
        yield identifiers, state, [future.result() for future in futures]


def sampled_requests(ids, cumulative_weights, rng, steps, batch_size):
    # Lookahead never advances the RNG saved by the last executed optimizer step.
    lookahead = random.Random(0)
    lookahead.setstate(rng.getstate())
    for _ in range(steps):
        identifiers = lookahead.choices(ids, cum_weights=cumulative_weights, k=batch_size)
        yield identifiers, lookahead.getstate()


def read_batches(cache, requests, workers):
    with BatchReader(cache, workers) as reader:
        yield from reader.batches(requests)


def training_batches(cache, cumulative_weights, rng, step_count, batch_size, workers, benchmark_steps, benchmark_path):
    def read_steps(count, reader_workers):
        requests = sampled_requests(cache.ids, cumulative_weights, rng, count, batch_size)
        return read_batches(cache, requests, reader_workers)

    if workers > 1 and benchmark_path.exists():
        decision = json.loads(benchmark_path.read_text())
        if decision["requested_workers"] == workers and decision["selected_workers"] in (1, workers):
            workers = decision["selected_workers"]
            print("CACHE_IO_WORKERS", workers, "from benchmark", flush=True)
    elif workers > 1 and benchmark_steps > 0 and step_count >= 4 * benchmark_steps:
        timings = {1: [], workers: []}
        for trial_workers in (1, workers, workers, 1):
            started = time.monotonic()
            yield from read_steps(benchmark_steps, trial_workers)
            seconds = time.monotonic() - started
            timings[trial_workers].append(seconds)
            print("CACHE_IO_TRIAL", "workers", trial_workers, "steps", benchmark_steps, "seconds", round(seconds, 3), flush=True)
        serial = sum(timings[1])
        parallel = sum(timings[workers])
        selected = workers if parallel < serial * .95 else 1
        write_json(benchmark_path, {"requested_workers": workers, "selected_workers": selected,
                                   "steps_per_trial": benchmark_steps, "seconds": timings,
                                   "parallel_speedup": serial / parallel})
        print("CACHE_IO_WORKERS", selected, "parallel_speedup", round(serial / parallel, 3), flush=True)
        workers = selected
        step_count -= 4 * benchmark_steps
    yield from read_steps(step_count, workers)


def validate_row(row):
    if not isinstance(row.get("source_group"), str) or not row["source_group"].strip():
        raise ValueError(f"Missing audio/video source group: {row['id']}")
    choices = row["choices"]
    gold = int(row["gold_index"])
    if len(choices) < 2 or len(choices) != len(set(choices)) or not 0 <= gold < len(choices):
        raise ValueError(f"Invalid unique candidate set: {row['id']}")
    if choices[gold] != row["answer"] or len(row["b"]) != len(choices):
        raise ValueError(f"Candidate/gold mismatch: {row['id']}")
    if int(row["correct"]) not in (0, 1):
        raise ValueError("Correctness labels must be binary")
    for value in [row["prediction_b"], *row["b"]]:
        if value.ndim != 2 or value.shape[1] != 4101 or not len(value) or not torch.isfinite(value).all():
            raise ValueError(f"Invalid token features: {row['id']}")
    audio = row["e"]
    if audio.ndim != 2 or audio.shape[1] != 2048 or not len(audio) or not torch.isfinite(audio).all():
        raise ValueError(f"Invalid acoustic features: {row['id']}")


def load_head(source, device, checkpoint=None):
    source = Path(source).resolve()
    spec = importlib.util.spec_from_file_location("avqa_selected_head", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.USE_AUDIO = module.USE_PROB = module.USE_TEXT = True
    module.USE_TOP4 = False
    model = module.AttentionAudioHead(num_heads=4, attention_dropout=0.1)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["variant"] != "HLAE" or state["list_lambda"] != 1.0:
            raise ValueError("Expected selected HLAE joint-loss checkpoint")
        if state.get("head_source_sha256") != sha256(source):
            raise ValueError("Checkpoint and head source differ")
        model.load_state_dict(state["state_dict"], strict=True)
    if hasattr(model, "token_fuse") or model.pooling_dim not in (320, 416):
        raise ValueError("Wrong head architecture")
    if sum(p.numel() for p in model.parameters()) <= 0:
        raise ValueError("Head parameter count changed")
    return model.to(device)


class PromptHStore:
    """Read-only sharded SQLite store for sidecar pure-question prompt_h [P_q, 2048] tensors."""
    def __init__(self, directory: Path):
        self.paths = sorted(Path(directory).glob("prompt_h-*.sqlite"))
        if not self.paths:
            raise FileNotFoundError(f"No prompt_h-*.sqlite found in {directory}")
        self.dbs = [sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False) for p in self.paths]
        self.id_to_shard = {}
        for si, db in enumerate(self.dbs):
            for (rid,) in db.execute("SELECT id FROM samples"):
                self.id_to_shard[rid] = si

    def get(self, rid: str):
        si = self.id_to_shard[rid]
        blob = self.dbs[si].execute("SELECT payload FROM samples WHERE id=?", (rid,)).fetchone()[0]
        return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)["prompt_h"]

    def close(self):
        for db in self.dbs:
            db.close()


def safe_opt_idx(idx):
    if idx is None:
        return 8
    v = int(idx)
    return v if 0 <= v < 8 else 8


def make_batch(features, audio, prompt_h, option_idxs, device):
    token = pad_sequence([x.float() for x in features], batch_first=True).to(device)
    audios = pad_sequence([audio.float() for _ in features], batch_first=True).to(device)
    prompts = pad_sequence([prompt_h.float() for _ in features], batch_first=True).to(device)
    tm = torch.arange(token.shape[1], device=device)[None] < torch.tensor([len(x) for x in features], device=device)[:, None]
    am = (torch.arange(audios.shape[1], device=device)[None] < len(audio)).expand(len(features), -1)
    pm = (torch.arange(prompts.shape[1], device=device)[None] < len(prompt_h)).expand(len(features), -1)
    oi = torch.tensor([safe_opt_idx(i) for i in option_idxs], dtype=torch.long, device=device)
    return token, tm, audios, am, prompts, pm, oi


def make_multi_batch(features, audios, prompt_hs, option_idxs, device):
    """Pad independent token/audio/prompt_h/option_idx tuples into one real GPU batch."""
    if len(features) != len(audios) or len(features) != len(prompt_hs) or len(features) != len(option_idxs) or not features:
        raise ValueError("Feature/audio/prompt/option batch mismatch")
    token = pad_sequence([value.float() for value in features], batch_first=True).to(device)
    audio = pad_sequence([value.float() for value in audios], batch_first=True).to(device)
    prompt = pad_sequence([value.float() for value in prompt_hs], batch_first=True).to(device)
    token_lengths = torch.tensor([len(value) for value in features], device=device)
    audio_lengths = torch.tensor([len(value) for value in audios], device=device)
    prompt_lengths = torch.tensor([len(value) for value in prompt_hs], device=device)
    token_mask = torch.arange(token.shape[1], device=device)[None] < token_lengths[:, None]
    audio_mask = torch.arange(audio.shape[1], device=device)[None] < audio_lengths[:, None]
    prompt_mask = torch.arange(prompt.shape[1], device=device)[None] < prompt_lengths[:, None]
    oi = torch.tensor([safe_opt_idx(i) for i in option_idxs], dtype=torch.long, device=device)
    return token, token_mask, audio, audio_mask, prompt, prompt_mask, oi


def scalar_metrics(rows):
    y = np.asarray([r["correct"] for r in rows], dtype=np.float64)
    p = np.asarray([r["confidence"] for r in rows], dtype=np.float64)
    z = np.asarray([r["logit"] for r in rows], dtype=np.float64)
    # Tie-aware AUROC without sklearn/pandas dependency on cluster Python.
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    auroc = None
    if pos and neg:
        order = np.argsort(p, kind="stable")
        rank_sum = 0.0
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and p[order[end]] == p[order[start]]:
                end += 1
            rank_sum += ((start + 1 + end) / 2) * y[order[start:end]].sum()
            start = end
        auroc = float((rank_sum - pos * (pos + 1) / 2) / (pos * neg))
    err = y == 0
    decision = p >= .5
    bins = []
    ece = 0.0
    for i in range(10):
        keep = (p >= i / 10) & ((p < (i + 1) / 10) if i < 9 else (p <= 1))
        if keep.any():
            c, a = float(p[keep].mean()), float(y[keep].mean())
            ece += float(keep.mean()) * abs(c - a)
            bins.append({"lower": i / 10, "upper": (i + 1) / 10, "n": int(keep.sum()), "confidence": c, "accuracy": a})
    return {"n": len(rows), "accuracy": float((decision == y).mean()), "base_accuracy": float(y.mean()),
            "candidate_bce": float(np.mean(np.logaddexp(0, z) - y * z)), "candidate_auroc": auroc,
            "brier": float(np.mean((p - y) ** 2)), "ece": ece,
            "error_recall": float((err & ~decision).sum() / neg) if neg else None,
            "correct_recall": float(((y == 1) & decision).sum() / pos) if pos else None,
            "mean_confidence": float(p.mean()), "positive": pos, "negative": neg,
            "tp": int(((y == 1) & decision).sum()), "tn": int((err & ~decision).sum()),
            "fp": int((err & decision).sum()), "fn": int(((y == 1) & ~decision).sum()),
            "calibration_bins": bins}


@torch.inference_mode()
def evaluate(model, cache, prompt_store, device, predictions_path=None, *, workers=1, should_stop=lambda: False):
    model.eval()
    grouped, output_rows = {}, []
    requests = ((cache.ids[start:start + 16], None) for start in range(0, len(cache), 16))
    loaded = read_batches(cache, requests, workers)
    for index, row in enumerate(row for _, _, rows in loaded for row in rows):
        if should_stop():
            print("VALIDATION_PAUSED", index, len(cache), flush=True)
            sys.exit(75)
        validate_row(row)
        ph = row["prompt_h"]
        pred_logits = model(*make_batch([row["prediction_b"]], row["e"], ph, [row.get("prediction_index")], device))
        candidates = model(*make_batch(row["b"], row["e"], ph, list(range(len(row["b"]))), device))
        if not torch.isfinite(pred_logits).all() or not torch.isfinite(candidates).all():
            raise ValueError("Non-finite evaluation output")
        reranked = int(candidates.argmax())
        task = row["task"]
        item = {"id": row["id"], "task": task, "split": row["split"], "question": row["question"],
                "reference": row["answer"], "prediction": row["prediction"], "raw_prediction": row["raw_prediction"],
                "correct": int(row["correct"]), "logit": float(pred_logits.item()),
                "confidence": float(pred_logits.sigmoid().item()), "match_status": row["match_status"],
                "terminated": row["terminated"], "choices": row["choices"], "gold_index": int(row["gold_index"]),
                "candidate_logits": candidates.cpu().tolist(), "reranked_index": reranked,
                "reranked_correct": int(reranked == int(row["gold_index"]))}
        output_rows.append(item)
        grouped.setdefault(task, []).append(item)
        if (index + 1) % 500 == 0:
            print("EVAL_PROGRESS", index + 1, len(cache), flush=True)
    by_task = {}
    for task, rows in grouped.items():
        by_task[task] = scalar_metrics(rows)
        by_task[task]["rerank_accuracy"] = float(np.mean([r["reranked_correct"] for r in rows]))
    pooled = scalar_metrics(output_rows)
    pooled["rerank_accuracy"] = float(np.mean([r["reranked_correct"] for r in output_rows]))
    keys = ("accuracy", "base_accuracy", "candidate_bce", "candidate_auroc", "brier", "ece", "error_recall", "correct_recall", "mean_confidence", "rerank_accuracy")
    macro = {k: float(np.mean([v[k] for v in by_task.values() if v[k] is not None])) if any(v[k] is not None for v in by_task.values()) else None for k in keys}
    if predictions_path:
        path = Path(predictions_path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for row in output_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(path)
    return {"tasks": by_task, "macro": macro, "pooled": pooled}


def scan_training(cache):
    count = 0
    mean, m2 = torch.zeros(5, dtype=torch.float64), torch.zeros(5, dtype=torch.float64)
    stats = Counter()
    groups = set()
    for index, row in enumerate(cache):
        validate_row(row)
        if row["split"] != "train":
            raise ValueError("Training cache contains a non-training split")
        value = row["prediction_b"][:, 2048:2053].double()
        n = len(value)
        delta = value.mean(0) - mean
        mean += delta * n / (count + n)
        m2 += ((value - value.mean(0)) ** 2).sum(0) + delta ** 2 * count * n / (count + n)
        count += n
        stats["questions"] += 1
        stats["prediction_positive"] += int(row["correct"])
        stats["prediction_negative"] += 1 - int(row["correct"])
        stats["candidate_entries"] += len(row["choices"])
        stats["unmatched_predictions"] += int(row["match_status"] != "matched")
        groups.add(str(row["source_group"]))
        if (index + 1) % 1000 == 0:
            print("TRAIN_CACHE_SCAN", index + 1, len(cache), flush=True)
    std = (m2 / max(count - 1, 1)).sqrt().clamp_min(1e-6)
    return {"selected_mean": mean[0].float(), "selected_std": std[0].float(), "top4_mean": mean[1:].float(), "top4_std": std[1:].float()}, dict(stats), groups


def load_cache_stats(path, train, val):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        value = json.load(handle)
    if value.get("schema_version") != 1 or value.get("kind") != "merged":
        raise ValueError("Unsupported cache-statistics file")
    rows = value["splits"]
    if rows["train"]["records"] != len(train) or rows["val"]["records"] != len(val):
        raise ValueError("Cache-statistics record count differs from feature cache")
    train_manifest = next(iter({json.loads(item["metadata"]["manifest_sha256"]) for item in train.metadata}))
    val_manifest = next(iter({json.loads(item["metadata"]["manifest_sha256"]) for item in val.metadata}))
    if rows["train"]["manifest_sha256"] != train_manifest or rows["val"]["manifest_sha256"] != val_manifest:
        raise ValueError("Cache-statistics manifest differs from feature cache")
    overlap = set(rows["train"]["source_groups"]) & set(rows["val"]["source_groups"])
    if overlap:
        raise ValueError(f"Train/validation source-group leakage: {next(iter(overlap))}")
    mean = torch.tensor(rows["train"]["mean"], dtype=torch.float32)
    std = torch.tensor(rows["train"]["std"], dtype=torch.float32).clamp_min(1e-6)
    normalizers = {"selected_mean": mean[0], "selected_std": std[0],
                   "top4_mean": mean[1:], "top4_std": std[1:]}
    return normalizers, rows["train"]["counts"], set(rows["train"]["source_groups"]), set(rows["val"]["source_groups"])


WEIGHT_FORMULAS = {
    "old": (lambda d: 1 + 3 * d, "1+3*abs(c-y)"),
    "capped": (lambda d: 1 + 2 * min(d, 0.75), "capped:1+2*min(|c-y|,0.75)"),
}
WEIGHT_FN, WEIGHT_FORMULA_NAME = WEIGHT_FORMULAS["old"]


@torch.inference_mode()
def fixed_weights(model, cache, prompt_store, device, output, checkpoint_sha, should_stop=lambda: False, batch_size=16, workers=1):
    model.eval()
    output = Path(output)
    partial = output.with_suffix(output.suffix + ".partial.jsonl")
    rows = []
    if partial.exists():
        with partial.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if [row["id"] for row in rows] != cache.ids[:len(rows)]:
            raise ValueError("Difficulty-score partial file is not a cache-ID prefix")
        print("RESUMED_DIFFICULTY_SCORE", len(rows), len(cache), flush=True)
    with partial.open("a", encoding="utf-8") as handle:
        requests = ((cache.ids[start:start + batch_size], None)
                    for start in range(len(rows), len(cache), batch_size))
        for _, _, batch_rows in read_batches(cache, requests, workers):
            if any(row["split"] != "train" for row in batch_rows):
                raise ValueError("Only TRAIN labels may define difficulty weights")
            logits = model(*make_multi_batch(
                [row["prediction_b"] for row in batch_rows],
                [row["e"] for row in batch_rows],
                [row["prompt_h"] for row in batch_rows],
                [row.get("prediction_index") for row in batch_rows], device))
            confidences = logits.sigmoid().cpu().tolist()
            for row, confidence in zip(batch_rows, confidences):
                label = int(row["correct"])
                difficulty = abs(confidence - label)
                item = {"id": row["id"], "confidence": confidence, "label": label,
                        "difficulty": difficulty, "weight": WEIGHT_FN(difficulty)}
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                rows.append(item)
            if len(rows) % 1000 < batch_size:
                handle.flush()
                print("TRAIN_DIFFICULTY_SCORE", len(rows), len(cache), flush=True)
            if should_stop():
                handle.flush()
                print("DIFFICULTY_CHECKPOINT_COMPLETE", len(rows), len(cache), flush=True)
                sys.exit(75)
    weights = [row["weight"] for row in rows]
    denominator = sum(weights)
    for row in rows:
        row["probability"] = row["weight"] / denominator
    write_json(output, {"schema_version": 1, "split": "train", "formula": WEIGHT_FORMULA_NAME, "frozen": True,
                        "checkpoint_sha256": checkpoint_sha, "cache_identity": cache.identity, "rows": rows})
    partial.unlink(missing_ok=True)
    return weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-cache", type=Path, required=True)
    p.add_argument("--val-cache", type=Path, required=True)
    p.add_argument("--train-manifest", type=Path)
    p.add_argument("--val-manifest", type=Path)
    p.add_argument("--train-id-allowlist", type=Path,
                   help="Optional newline-delimited TRAIN IDs; cache and manifest are still fully verified first")
    p.add_argument("--target-validation", action="store_true",
                   help="Audit flag: validation contains target benchmark labels used for checkpoint selection")
    p.add_argument("--head-source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache-stats", type=Path)
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument("--initial-checkpoint", type=Path)
    p.add_argument("--batch-questions", type=int, default=16)
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--io-workers", type=int, default=1)
    p.add_argument("--io-benchmark-steps", type=int, default=0)
    p.add_argument("--run-budget-seconds", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--val-id-allowlist", type=Path)
    p.add_argument("--test-cache", type=Path)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--weight-formula", choices=("old", "capped"), default="old")
    args = p.parse_args()
    global WEIGHT_FN, WEIGHT_FORMULA_NAME
    WEIGHT_FN, WEIGHT_FORMULA_NAME = WEIGHT_FORMULAS[args.weight_formula]
    args.epochs = args.epochs or (20 if args.stage == 1 else 5)
    args.lr = args.lr or (5e-4 if args.stage == 1 else 5e-5)
    args.seed = args.seed if args.seed is not None else (20261113 if args.stage == 1 else 20261120)
    if args.stage == 2 and not args.initial_checkpoint:
        p.error("Stage 2 requires its own stage-1 --initial-checkpoint")
    if args.stage == 1 and args.initial_checkpoint:
        p.error("Stage 1 starts from a fresh head, not a prior dataset checkpoint")
    if min(args.batch_questions, args.epochs, args.lr) <= 0:
        p.error("Positive optimizer/batch/epoch settings required")
    if args.io_workers < 1 or min(args.io_benchmark_steps, args.run_budget_seconds) < 0:
        p.error("I/O workers must be positive and timing limits nonnegative")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists() and not args.resume:
        raise FileExistsError("Use --resume or a fresh output directory")
    started = time.monotonic()
    deadline = started + args.run_budget_seconds if args.run_budget_seconds else math.inf
    slurm_end = os.environ.get("SLURM_JOB_END_TIME", "")
    if slurm_end.isdecimal():
        deadline = min(deadline, started + int(slurm_end) - time.time() - 900)
    stop_requested = False

    def should_stop():
        return stop_requested or time.monotonic() >= deadline

    def request_checkpoint(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print("CHECKPOINT_SIGNAL", signum, flush=True)

    signal.signal(signal.SIGUSR1, request_checkpoint)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = random.Random(args.seed)
    train = FeatureCache(args.train_cache, 4 if args.smoke else None, args.train_manifest,
                         args.train_id_allowlist)
    val = FeatureCache(args.val_cache, 4 if args.smoke else None, args.val_manifest, args.val_id_allowlist)
    test_fc = FeatureCache(args.test_cache, 4 if args.smoke else None) if args.test_cache else None
    if args.target_validation:
        roles = {json.loads(item["metadata"].get("validation_role", "null")) for item in val.metadata}
        if roles != {"checkpoint_selection_mmau_mmar"}:
            raise ValueError(f"Target-validation cache lacks the required audit marker: {roles}")
    if set(train.ids) & set(val.ids):
        raise ValueError("Training and validation IDs overlap")
    if args.cache_stats:
        normalizers, counts, train_groups, val_groups = load_cache_stats(args.cache_stats, train, val)
        print("CACHE_STATS_LOADED", args.cache_stats, counts, flush=True)
    else:
        normalizers, counts, train_groups = scan_training(train)
        val_groups = set()
        for row in val:
            if not args.val_id_allowlist and row["split"] not in ("val", "validation", "dev"):
                raise ValueError("Validation cache must not contain train/test examples")
            val_groups.add(str(row["source_group"]))
    if train_groups & val_groups:
        raise ValueError("Training and validation source audio/video groups overlap")
    if args.stage == 2:
        initial = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=False)
        if initial["stage"] != 1:
            raise ValueError("Difficulty continuation must start from its stage-1 checkpoint")
        for name, identity in (("train_cache_identity", train.identity), ("val_cache_identity", val.identity)):
            if initial["protocol"][name] != identity:
                raise ValueError(f"Stage-1 checkpoint uses a different {name}")
        initial_val = initial["validation"]
        del initial
    train_prompts = val_prompts = None
    model = load_head(args.head_source, args.device, args.initial_checkpoint)
    if args.stage == 1:
        for name, tensor in normalizers.items():
            getattr(model, name).copy_(tensor.to(args.device))
    normalizer_snapshot = {name: getattr(model, name).detach().cpu().clone() for name in NORMALIZERS}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    initial_sha = sha256(args.initial_checkpoint) if args.initial_checkpoint else None
    weights_path = output / "fixed_train_weights.json"
    benchmark_path = output / "io_benchmark.json"
    weights, trust_threshold = None, None
    if args.stage == 2:
        if args.resume and weights_path.exists():
            wf = json.loads(weights_path.read_text())
            assert wf["checkpoint_sha256"] == initial_sha and wf["cache_identity"] == train.identity
            assert wf["split"] == "train" and wf["frozen"]
            assert [r["id"] for r in wf["rows"]] == train.ids
            weights = [r["weight"] for r in wf["rows"]]
            assert all(math.isfinite(w) and 0 <= w <= 4 for w in weights) and sum(weights) > 0
        else:
            weights = fixed_weights(model, train, train_prompts, args.device, weights_path, initial_sha,
                                    should_stop=should_stop, batch_size=args.batch_questions,
                                    workers=args.io_workers)
        trust_threshold = initial_val["macro"]["accuracy"] - .005
    cumulative_weights = list(accumulate(weights)) if weights is not None else None
    steps = 1 if args.smoke else max(1, math.ceil(len(train) / args.batch_questions) // 2)
    epochs = 1 if args.smoke else args.epochs
    protocol = {"stage": args.stage, "variant": "HLAE", "audio_gate": True, "token_fuse": False, "use_top4": False,
                "head_source_sha256": sha256(args.head_source), "loss": "original generated prediction BCE + all-candidate CE", "list_lambda": 1.0,
                "bce_scope": "original_generated_prediction_only", "negative_supplements": 0, "frozen_backbone": True,
                "sampler": "uniform_with_replacement" if args.stage == 1 else "fixed_train_difficulty_with_replacement",
                "weight_formula": None if args.stage == 1 else WEIGHT_FORMULA_NAME, "importance_correction": False,
                "normalization": "streaming TRAIN generated prediction token logp only; inherited unchanged in stage 2",
                "normalization_change_from_prior": "No synthetic supplemental pair exists in this new generated cache; original old fit included both pair members",
                "selection": ("target MMAU/MMAR validation macro rerank, tie lower prediction BCE" if args.target_validation else "validation macro rerank, tie lower prediction BCE") if args.stage == 1 else "eligible if val correctness >= own stage1 val correctness - 0.005; then rerank, then correctness; fallback correctness then rerank",
                "validation_trust_threshold": trust_threshold, "epoch_zero_eligible": args.stage == 2,
                "epochs": epochs, "patience": args.patience if args.stage == 1 else None, "batch_questions": args.batch_questions,
                "steps_per_epoch": steps, "scaling": "ceil(n_train / batch_questions), independent of original six-task count",
                "lr": args.lr, "optimizer": "Adam; reset between stages", "seed": args.seed, "train_counts": counts,
                "train_id_allowlist": str(args.train_id_allowlist.resolve()) if args.train_id_allowlist else None,
                "train_id_allowlist_sha256": sha256(args.train_id_allowlist) if args.train_id_allowlist else None,
                "train_id_allowlist_records": len(train) if args.train_id_allowlist else None,
                "train_cache": str(args.train_cache), "val_cache": str(args.val_cache), "train_cache_identity": train.identity,
                "val_cache_identity": val.identity, "initial_checkpoint_sha256": initial_sha,
                "test_accessed": bool(args.target_validation),
                "validation_role": "MMAU+MMAR target benchmark checkpoint selection" if args.target_validation else "source-domain validation",
                "smoke": args.smoke, "resume_granularity": "optimizer step, including optimizer and RNG states"}
    write_json(output / "protocol.json", protocol)
    write_json(output / "run_args.json", vars(args))
    print("PROTOCOL", json.dumps(protocol), flush=True)
    history, sampling_history, start_epoch, stale, best_epoch, best_value = [], [], 1, 0, None, None
    step_progress_path = output / "step_progress.pt"

    def selection(report):
        m = report["macro"]
        if args.stage == 1:
            return (m["rerank_accuracy"], -m["candidate_bce"])
        eligible = m["accuracy"] >= trust_threshold
        return (float(eligible), m["rerank_accuracy"] if eligible else m["accuracy"], m["accuracy"] if eligible else m["rerank_accuracy"])

    def checkpoint(epoch, report):
        return {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "stage": args.stage,
                "variant": "HLAE", "list_lambda": 1.0, "head_source_sha256": protocol["head_source_sha256"],
                "initial_checkpoint_sha256": initial_sha, "bce_scope": "original_prediction_only", "ce_scope": "all_original_options",
                "validation": report, "selection_value": selection(report), "history": history, "sampling_history": sampling_history,
                "best_value": best_value, "best_epoch": best_epoch, "stale": stale, "protocol": protocol,
                "sampler_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else None}

    if args.resume and (output / "last.pt").exists():
        last = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        for key in ("stage", "head_source_sha256", "train_cache_identity", "val_cache_identity", "initial_checkpoint_sha256", "batch_questions", "lr", "seed", "smoke"):
            if last["protocol"][key] != protocol[key]:
                raise ValueError(f"Resume protocol mismatch: {key}")
        model.load_state_dict(last["state_dict"], strict=True)
        optimizer.load_state_dict(last["optimizer"])
        rng.setstate(last["sampler_rng"])
        torch.set_rng_state(last["torch_rng"])
        if last["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(last["cuda_rng"])
        history, sampling_history = last["history"], last["sampling_history"]
        best_value, best_epoch, stale = tuple(last["best_value"]), last["best_epoch"], last["stale"]
        start_epoch = last["epoch"] + 1
        print("RESUMED_COMPLETED_EPOCH", last["epoch"], flush=True)
    elif args.stage == 2:
        best_value, best_epoch = selection(initial_val), 0
        history.append({"epoch": 0, "seconds": 0, "training_losses": None, **initial_val})
        atomic_save(checkpoint(0, initial_val), output / "best.pt")
        atomic_save(checkpoint(0, initial_val), output / "last.pt")
        write_json(output / "history.json", history)

    progress = None
    if args.resume and step_progress_path.exists():
        progress = torch.load(step_progress_path, map_location="cpu", weights_only=False)
        for key in ("stage", "head_source_sha256", "train_cache_identity", "val_cache_identity", "initial_checkpoint_sha256", "batch_questions", "lr", "seed", "smoke"):
            if progress["protocol"][key] != protocol[key]:
                raise ValueError(f"Step-resume protocol mismatch: {key}")
        if progress["epoch"] < start_epoch:
            step_progress_path.unlink()
            progress = None
        else:
            model.load_state_dict(progress["state_dict"], strict=True)
            optimizer.load_state_dict(progress["optimizer"])
            rng.setstate(progress["sampler_rng"])
            torch.set_rng_state(progress["torch_rng"])
            if progress["cuda_rng"] is not None:
                torch.cuda.set_rng_state_all(progress["cuda_rng"])
            history, sampling_history = progress["history"], progress["sampling_history"]
            best_value, best_epoch, stale = progress["best_value"], progress["best_epoch"], progress["stale"]
            start_epoch = progress["epoch"]
            print("RESUMED_PARTIAL_EPOCH", start_epoch, "next_step", progress["next_step"], flush=True)

    for epoch in range(start_epoch, epochs + 1):
        if args.stage == 1 and stale >= args.patience:
            break
        epoch_started = time.monotonic()
        model.train()
        if progress is not None and progress["epoch"] == epoch:
            first_step = progress["next_step"]
            bce_sum, ce_sum = progress["bce_sum"], progress["ce_sum"]
            draws, totals = Counter(progress["draws"]), Counter(progress["totals"])
            schedule_state = progress["schedule_state"]
            epoch_elapsed_before = progress["epoch_elapsed_seconds"]
            progress = None
        else:
            first_step, bce_sum, ce_sum = 0, 0.0, 0.0
            draws, totals = Counter(), Counter()
            schedule_state = bytes(32)
            epoch_elapsed_before = 0.0

        def save_step_progress(next_step):
            atomic_save({
                "protocol": protocol, "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "next_step": next_step, "bce_sum": bce_sum, "ce_sum": ce_sum,
                "draws": dict(draws), "totals": dict(totals), "schedule_state": schedule_state,
                "epoch_elapsed_seconds": epoch_elapsed_before + time.monotonic() - epoch_started,
                "history": history, "sampling_history": sampling_history, "best_value": best_value,
                "best_epoch": best_epoch, "stale": stale, "sampler_rng": rng.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else None,
            }, step_progress_path)

        batches = training_batches(train, cumulative_weights, rng, steps - first_step,
                                   1 if args.smoke else args.batch_questions, args.io_workers,
                                   args.io_benchmark_steps, benchmark_path)
        window_started = time.monotonic()
        window_step = first_step
        for step, (selected_ids, sampled_state, selected_rows) in enumerate(batches, first_step):
            rng.setstate(sampled_state)
            optimizer.zero_grad(set_to_none=True)
            batch_prompts = [row["prompt_h"] for row in selected_rows]
            prediction_logits = model(*make_multi_batch(
                [row["prediction_b"] for row in selected_rows],
                [row["e"] for row in selected_rows],
                batch_prompts,
                [row.get("prediction_index") for row in selected_rows], args.device))
            labels = torch.tensor([float(row["correct"]) for row in selected_rows], device=args.device)
            smooth_labels = labels * (1.0 - args.label_smoothing) + 0.5 * args.label_smoothing
            bce_values = nn.functional.binary_cross_entropy_with_logits(prediction_logits, smooth_labels, reduction="none")
            candidate_features, candidate_audio, candidate_prompts, candidate_opt_idxs, candidate_counts = [], [], [], [], []
            for row, ph in zip(selected_rows, batch_prompts):
                candidate_features.extend(row["b"])
                candidate_audio.extend([row["e"]] * len(row["b"]))
                candidate_prompts.extend([ph] * len(row["b"]))
                candidate_opt_idxs.extend(range(len(row["b"])))
                candidate_counts.append(len(row["b"]))
            candidate_logits = model(*make_multi_batch(candidate_features, candidate_audio, candidate_prompts, candidate_opt_idxs, args.device))
            ce_values = []
            offset = 0
            for row, size in zip(selected_rows, candidate_counts):
                logits = candidate_logits[offset:offset + size]
                ce_values.append(nn.functional.cross_entropy(
                    logits[None], torch.tensor([row["gold_index"]], device=args.device), label_smoothing=args.label_smoothing))
                offset += size
            ce_values = torch.stack(ce_values)
            if not torch.isfinite(bce_values).all() or not torch.isfinite(ce_values).all():
                raise ValueError("Non-finite training loss")
            total_opt_steps = max(1, epochs * steps)
            cur_opt_step = (epoch - 1) * steps + step
            warmup_steps = max(1, int(0.05 * total_opt_steps))
            min_lr = args.lr * 0.05
            if cur_opt_step < warmup_steps:
                cur_lr = args.lr * (cur_opt_step + 1) / warmup_steps
            else:
                prog = min(1.0, (cur_opt_step - warmup_steps) / max(1, total_opt_steps - warmup_steps))
                cur_lr = min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            (bce_values.mean() + ce_values.mean()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            bce_sum += float(bce_values.detach().sum())
            ce_sum += float(ce_values.detach().sum())
            for identifier, row in zip(selected_ids, selected_rows):
                draws[identifier] += 1
                schedule_state = hashlib.sha256(schedule_state + identifier.encode() + b"\n").digest()
                totals["questions"] += 1
                totals["bce_positive"] += int(row["correct"])
                totals["bce_negative"] += 1 - int(row["correct"])
                totals["ce_candidate_entries"] += len(row["choices"])
            if (step + 1) % 100 == 0:
                now = time.monotonic()
                print("TRAIN_PROGRESS", "stage", args.stage, "epoch", epoch, "step", step + 1, steps,
                      "steps_per_second", round((step + 1 - window_step) / max(now - window_started, 1e-6), 3), flush=True)
                window_step, window_started = step + 1, now
            stopping = should_stop()
            if (step + 1) % 500 == 0 or stopping:
                save_step_progress(step + 1)
            if stopping:
                print("STEP_CHECKPOINT_COMPLETE", "epoch", epoch, "next_step", step + 1, flush=True)
                sys.exit(75)
        if first_step < steps:
            save_step_progress(steps)
        report = evaluate(model, val, val_prompts, args.device, workers=args.io_workers, should_stop=should_stop)
        losses = {"prediction_bce": bce_sum / totals["questions"], "all_candidate_ce": ce_sum / totals["questions"]}
        epoch_seconds = epoch_elapsed_before + time.monotonic() - epoch_started
        test_report = evaluate(model, test_fc, None, args.device, workers=args.io_workers, should_stop=should_stop) if test_fc is not None else None
        rec = {"epoch": epoch, "seconds": epoch_seconds, "training_losses": losses, **report}
        if test_report is not None:
            rec["test"] = test_report
        history.append(rec)
        sampling_history.append({"epoch": epoch, **totals, "unique_questions": len(draws), "optimizer_updates": steps,
                                 "schedule_sha256": schedule_state.hex(), "max_draws_per_question": max(draws.values())})
        value = selection(report)
        improved = best_value is None or value > best_value
        if improved:
            best_value, best_epoch, stale = value, epoch, 0
        else:
            stale += 1
        if improved:
            atomic_save(checkpoint(epoch, report), output / "best.pt")
        atomic_save(checkpoint(epoch, report), output / "last.pt")
        step_progress_path.unlink(missing_ok=True)
        write_json(output / "history.json", history)
        write_json(output / "sampling_history.json", sampling_history)
        print("EPOCH_COMPLETE", epoch, "seconds", round(epoch_seconds, 1), "losses", losses, "validation", report["macro"], "best_epoch", best_epoch, flush=True)
        if test_report is not None:
            tm = test_report["tasks"]
            print("TEST_EVAL", epoch, "mmar_rerank", round(tm["mmar"]["rerank_accuracy"], 4), "mmar_auroc", round(tm["mmar"]["candidate_auroc"], 4), "mmau_rerank", round(tm["mmau"]["rerank_accuracy"], 4), "mmau_auroc", round(tm["mmau"]["candidate_auroc"], 4), "macro", test_report["macro"], flush=True)
    model.load_state_dict(torch.load(output / "best.pt", map_location=args.device, weights_only=False)["state_dict"], strict=True)
    for name, original in normalizer_snapshot.items():
        if not torch.equal(getattr(model, name).detach().cpu(), original):
            raise ValueError("Training changed fixed normalization buffers")
    report = evaluate(model, val, val_prompts, args.device, output / "val.predictions.jsonl", workers=args.io_workers,
                      should_stop=should_stop)
    write_json(output / "val.metrics.json", report)
    if test_fc is not None:
        best_test = evaluate(model, test_fc, None, args.device, output / "test.predictions.jsonl", workers=args.io_workers, should_stop=should_stop)
        write_json(output / "test.metrics.json", best_test)
        test_fc.close()
    protocol.update({"best_epoch": best_epoch, "completed_epochs": len([r for r in history if r["epoch"] > 0]),
                     "elapsed_seconds_this_process": time.monotonic() - started, "complete": True})
    write_json(output / "protocol.json", protocol)
    write_json(output / "complete.json", {"stage": args.stage, "checkpoint_sha256": sha256(output / "best.pt"), "best_epoch": best_epoch})
    train.close()
    val.close()
    print("HEAD_TRAIN_COMPLETE", args.stage, "best_epoch", best_epoch, flush=True)


if __name__ == "__main__":
    main()
