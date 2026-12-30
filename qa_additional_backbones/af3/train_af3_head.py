"""Train the two-stage H+L+A+E attention head on cached backbone features."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from heapq import merge
from itertools import accumulate
import json
import math
from pathlib import Path
import random
import sqlite3
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from feature_store import unpack_sample, unpack_tensor

AF3_DIM = 3584
AF3_BACKBONE = "nvidia/audio-flamingo-3-hf"
MAX_OPTIONS = 8


class AttentionAudioHead(nn.Module):
    """Prompt hidden states, selected log P, independent letter codes, and gated audio."""

    def __init__(self, letter_embeddings, selected_mean, selected_std, *, feature_dim=AF3_DIM):
        super().__init__()
        if letter_embeddings.shape != (MAX_OPTIONS + 1, feature_dim):
            raise ValueError(f"Expected letter embeddings [{MAX_OPTIONS + 1}, {feature_dim}]")
        if not torch.isfinite(letter_embeddings).all():
            raise ValueError("Non-finite letter embeddings")
        self.register_buffer("letter_embeddings", letter_embeddings.float())
        self.register_buffer("selected_mean", torch.as_tensor(selected_mean, dtype=torch.float32))
        self.register_buffer("selected_std", torch.as_tensor(selected_std, dtype=torch.float32))

        self.prompt_proj = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Dropout(0.3), nn.Linear(feature_dim, 128),
            nn.ReLU(), nn.Dropout(0.2),
        )
        self.selected = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
        self.letter_proj = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Dropout(0.2), nn.Linear(feature_dim, 32), nn.ReLU(),
        )
        self.query = nn.Linear(192, 128)
        self.audio_norm = nn.Sequential(nn.LayerNorm(feature_dim), nn.Dropout(0.3))
        self.audio_key = nn.Linear(feature_dim, 128)
        self.audio_value = nn.Linear(feature_dim, 128)
        self.audio_conv = nn.Conv1d(128, 128, kernel_size=5, padding=2, groups=128)
        self.audio_gate = nn.Sequential(nn.Linear(320, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.audio_gate[-1].weight)
        nn.init.zeros_(self.audio_gate[-1].bias)
        self.sentence_attention = nn.Sequential(
            nn.LayerNorm(320), nn.Linear(320, 128), nn.Tanh(), nn.Linear(128, 1),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(320), nn.Linear(320, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1),
        )

    @staticmethod
    def audio_position(length, device, dtype):
        positions = torch.arange(length, device=device, dtype=dtype)[:, None]
        frequencies = torch.exp(
            torch.arange(0, 128, 2, device=device, dtype=dtype) * (-math.log(10000.0) / 128)
        )
        angles = positions * frequencies
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)

    def forward(self, logp, audio, audio_mask, prompt, prompt_mask, option):
        prompt_features = self.prompt_proj(prompt)
        logp_features = self.selected((logp[:, None] - self.selected_mean) / self.selected_std)
        letter_features = self.letter_proj(self.letter_embeddings[option])
        query_features = torch.cat((
            prompt_features,
            logp_features[:, None].expand(-1, prompt.shape[1], -1),
            letter_features[:, None].expand(-1, prompt.shape[1], -1),
        ), dim=-1)

        query = self.query(query_features)
        normalized = self.audio_norm(audio)
        key = self.audio_key(normalized)
        key = key + self.audio_position(key.shape[1], key.device, key.dtype)[None]
        value = self.audio_value(normalized).masked_fill(~audio_mask[..., None], 0.0)
        value = value + self.audio_conv(value.transpose(1, 2)).transpose(1, 2)
        query, key, value = (
            x.unflatten(-1, (4, 32)).transpose(1, 2) for x in (query, key, value)
        )
        context = F.scaled_dot_product_attention(
            query, key, value, attn_mask=audio_mask[:, None, None, :],
            dropout_p=0.2 if self.training else 0.0,
        ).transpose(1, 2).flatten(-2)

        gate = self.audio_gate(torch.cat((query_features, context), dim=-1)).sigmoid()
        fused = torch.cat((query_features, gate * context), dim=-1)
        scores = self.sentence_attention(fused).squeeze(-1).masked_fill(~prompt_mask, -torch.inf)
        pooled = torch.einsum("bp,bpd->bd", scores.softmax(dim=-1), fused)
        return self.output(pooled).squeeze(-1)


class Cache:
    def __init__(self, path, feature_dim=AF3_DIM):
        self.path = path
        self.feature_dim = feature_dim
        self.db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            self.ids = [row[0] for row in self.db.execute("SELECT id FROM samples ORDER BY id")]
            if not self.ids:
                raise ValueError(f"Empty split cache: {path}")
        except (sqlite3.Error, ValueError):
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def indexed_payloads(self):
        for identifier, blob in self.db.execute("SELECT id,payload FROM samples ORDER BY id"):
            yield identifier, unpack_sample(blob, include_prompt=False)

    def payloads(self):
        for _, payload in self.indexed_payloads():
            yield payload

    def batch(self, ids):
        audios = {}
        rows = {}
        for identifier in dict.fromkeys(ids):
            audio_key, blob = self.db.execute(
                "SELECT audio_key,payload FROM samples WHERE id=?", (identifier,),
            ).fetchone()
            if audio_key not in audios:
                audio_row = self.db.execute("SELECT payload FROM audio WHERE key=?", (audio_key,)).fetchone()
                if audio_row is None:
                    raise ValueError(f"Missing audio {audio_key} for {identifier} in {self.path}")
                audios[audio_key] = unpack_tensor(audio_row[0])
            sample = unpack_sample(blob)
            sample["audio"] = audios[audio_key]
            check_row(sample, identifier, self.feature_dim)
            rows[identifier] = sample
        return [rows[identifier] for identifier in ids]


class ShardedCache:
    def __init__(self, caches):
        self.caches = caches
        self._owner = {}
        for cache in caches:
            for identifier in cache.ids:
                if identifier in self._owner:
                    raise ValueError(f"Duplicate sample ID across cache shards: {identifier}")
                self._owner[identifier] = cache
        self.ids = sorted(self._owner)

    def payloads(self):
        sources = [cache.indexed_payloads() for cache in self.caches]
        for _, payload in merge(*sources, key=lambda entry: entry[0]):
            yield payload

    def batch(self, ids):
        requests = {}
        for identifier in dict.fromkeys(ids):
            requests.setdefault(self._owner[identifier], []).append(identifier)
        loaded = {}
        for cache, selected in requests.items():
            loaded.update(zip(selected, cache.batch(selected)))
        return [loaded[identifier] for identifier in ids]


def check_row(row, identifier, feature_dim=AF3_DIM):
    if row["id"] != identifier:
        raise ValueError(f"Cache ID mismatch: {identifier}")
    for key in ("prompt_h", "audio"):
        value = row[key]
        if value.ndim != 2 or not len(value) or value.shape[1] != feature_dim:
            raise ValueError(f"Invalid {key} size in {identifier}: {tuple(value.shape)}")
    candidates = row["candidate_logp"]
    gold, prediction = row["gold_index"], row["prediction_index"]
    if not 2 <= len(candidates) <= MAX_OPTIONS or not 0 <= gold < len(candidates):
        raise ValueError(f"Invalid candidate set or gold index in {identifier}")
    if prediction is not None and not 0 <= prediction < len(candidates):
        raise ValueError(f"Invalid prediction index in {identifier}")
    gold_indices = row.get("gold_indices", [gold])
    if gold not in gold_indices or any(not 0 <= index < len(candidates) for index in gold_indices):
        raise ValueError(f"Invalid accepted gold indices in {identifier}")
    if row["correct"] != (prediction in gold_indices):
        raise ValueError(f"Label and candidate indices disagree in {identifier}")
    for value in (row["prediction_logp"], *candidates):
        if value.ndim != 1 or not len(value):
            raise ValueError(f"Invalid token log probabilities in {identifier}")


def batches(values, size):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def pad_features(values, device):
    features = pad_sequence(values, batch_first=True).to(device=device, dtype=torch.float32)
    lengths = torch.tensor([len(value) for value in values], device=device)
    mask = torch.arange(features.shape[1], device=device)[None] < lengths[:, None]
    return features, mask


def make_batch(rows, logps, options, device):
    logp = torch.stack([value.float().mean() for value in logps]).to(device)
    audio, audio_mask = pad_features([row["audio"] for row in rows], device)
    prompts, prompt_mask = pad_features([row["prompt_h"] for row in rows], device)
    option = torch.tensor(options, device=device, dtype=torch.long)
    return logp, audio, audio_mask, prompts, prompt_mask, option


def prediction_logits(model, rows, device):
    logps = [row["prediction_logp"] for row in rows]
    options = [MAX_OPTIONS if row["prediction_index"] is None else row["prediction_index"] for row in rows]
    return model(*make_batch(rows, logps, options, device))


def candidate_logits(model, rows, device):
    expanded = [
        (row, logp, index)
        for row in rows
        for index, logp in enumerate(row["candidate_logp"])
    ]
    candidate_rows, logps, options = zip(*expanded)
    flat = model(*make_batch(candidate_rows, logps, options, device))
    sizes = [len(row["candidate_logp"]) for row in rows]
    return flat.split(sizes)


def train_statistics(cache):
    count = positives = questions = 0
    total = squared = 0.0
    domains = []
    for row in cache.payloads():
        value = row["prediction_logp"].double()
        if value.ndim != 1 or not len(value) or not torch.isfinite(value).all():
            raise ValueError(f"Invalid training prediction log probabilities in {row['id']}")
        count += len(value)
        total += float(value.sum())
        squared += float(value.square().sum())
        positives += int(row["correct"])
        questions += 1
        domains.append(row.get("domain"))
    mean = total / count
    std = math.sqrt(max((squared - total * mean) / max(count - 1, 1), 1e-12))
    print(f"TRAIN_STATS questions={questions} correct={positives} wrong={questions - positives} "
          f"logp_mean={mean:.6f} logp_std={std:.6f}", flush=True)
    return mean, std, domains


def domain_weights(domains, mix, raw=None):
    """Allocate the specified probability mass to each training domain."""
    if set(domains) != set(mix):
        raise ValueError(f"Cache domains {list(Counter(domains))} do not match the requested domains {list(mix)}")
    if raw is None:
        raw = [1.] * len(domains)
    if len(raw) != len(domains):
        raise ValueError("Training weights are not aligned to the domain labels")
    totals = Counter()
    for domain, weight in zip(domains, raw):
        totals[domain] += weight
    return [weight * mix[domain] / totals[domain] for domain, weight in zip(domains, raw)]


def scalar_metrics(labels, scores):
    y, p = torch.as_tensor(labels, dtype=torch.float64), torch.as_tensor(scores, dtype=torch.float64)
    if not torch.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Evaluation scores must be finite probabilities in [0, 1]")
    decisions = p >= .5
    positives, n = int(y.sum()), len(y)
    negatives = n - positives
    auroc = None
    if positives and negatives:
        indices = p.argsort()
        _, counts = torch.unique_consecutive(p[indices], return_counts=True)
        right = counts.cumsum(0)
        midranks = right - (counts - 1) / 2.0
        rank_sum = (y[indices] * midranks.repeat_interleave(counts)).sum()
        auroc = float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))
    ece = 0.0
    bin_ids = (p * 10).long().clamp(max=9)
    for i in range(10):
        keep = bin_ids == i
        if keep.any():
            ece += float((p[keep] - y[keep]).sum().abs()) / n
    return {
        "n": n, "positive": positives, "negative": negatives,
        "correctness_accuracy": float((decisions == y.bool()).double().mean()),
        "generative_accuracy": float(y.mean()),
        "auroc": auroc, "ece": ece, "brier": float((p - y).square().mean()),
        "mean_confidence": float(p.mean()),
        "error_recall": float(((y == 0) & ~decisions).sum()) / negatives if negatives else None,
        "correct_recall": float(((y == 1) & decisions).sum()) / positives if positives else None,
    }


def macro_average(metrics):
    keys = metrics[0].keys() - {"n", "positive", "negative"}
    macro = {}
    for key in keys:
        values = [result[key] for result in metrics if result[key] is not None]
        macro[key] = sum(values) / len(values) if values else None
    return macro


def summarize(rows, score_key, rerank_key=None):

    def calculate(items):
        result = scalar_metrics([row["correct"] for row in items], [row[score_key] for row in items])
        if rerank_key:
            result["rerank_accuracy"] = sum(
                row[rerank_key] in row.get("gold_indices", [row["gold_index"]]) for row in items
            ) / len(items)
        return result

    def aggregate(items):
        groups = {}
        for row in items:
            groups.setdefault(row["task"], []).append(row)
        tasks = {task: calculate(group) for task, group in sorted(groups.items())}
        return {"pooled": calculate(items), "macro": macro_average(list(tasks.values())), "tasks": tasks}

    overall = aggregate(rows)
    if all(row.get("domain") is not None for row in rows):
        groups = {}
        for row in rows:
            groups.setdefault(row["domain"], []).append(row)
        domains = {domain: aggregate(items) for domain, items in sorted(groups.items())}
        overall["domains"] = domains
        overall["domain_macro"] = macro_average([report["macro"] for report in domains.values()])
    return overall


@torch.inference_mode()
def evaluate(model, cache, device, batch_size):
    model.eval()
    result = []
    for ids in batches(cache.ids, batch_size):
        rows = cache.batch(ids)
        predictions = prediction_logits(model, rows, device).cpu()
        candidates = candidate_logits(model, rows, device)
        candidate_scores = [value.cpu().tolist() for value in candidates]
        for row, logit, logits in zip(rows, predictions, candidate_scores):
            if not math.isfinite(logit) or not all(math.isfinite(value) for value in logits):
                raise ValueError(f"Non-finite evaluation logit in {row['id']}")
            result.append({
                "id": row["id"], "task": row["task"], "correct": int(row["correct"]),
                "domain": row.get("domain"),
                "prediction_index": row["prediction_index"], "gold_index": row["gold_index"],
                "gold_indices": row.get("gold_indices", [row["gold_index"]]),
                "raw_prediction": row["raw_prediction"], "ftp": float(row["ftp"]),
                "logit": float(logit), "confidence": float(logit.sigmoid()),
                "candidate_logits": logits, "reranked_index": max(range(len(logits)), key=logits.__getitem__),
            })
    return result


@torch.inference_mode()
def difficulty_weights(model, cache, device, batch_size):
    model.eval()
    weights = []
    for ids in batches(cache.ids, batch_size):
        rows = cache.batch(ids)
        probabilities = prediction_logits(model, rows, device).sigmoid().cpu().tolist()
        if not all(math.isfinite(value) for value in probabilities):
            raise ValueError("Non-finite Stage I confidence in the training set")
        weights.extend(1.0 + 1.5 * min(abs(p - row["correct"]), .75) for p, row in zip(probabilities, rows))
        if len(weights) == len(cache.ids) or len(weights) % (500 * batch_size) == 0:
            print(f"WEIGHT_SCAN {len(weights)}/{len(cache.ids)}", flush=True)
    return weights


def atomic_save(path, save):
    temporary = path.with_name(path.name + ".tmp")
    save(temporary)
    temporary.replace(path)


def write_json(path, value):
    atomic_save(path, lambda filename: filename.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    ))


def write_jsonl(path, rows):
    def save(filename):
        with filename.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    atomic_save(path, save)


def fit(args, model, train, val, stage, weights=None):
    epochs = args.s1_epochs if stage == 1 else args.s2_epochs
    lr = args.s1_lr if stage == 1 else args.s2_lr
    out = args.output / f"s{stage}"
    out.mkdir()
    rng = random.Random(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    total_steps = epochs * args.steps_per_epoch
    warmup_steps = max(1, int(.05 * total_steps))
    min_lr = lr * .05
    history, best_score, stale = [], -math.inf, 0
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        model.train()
        losses = []
        sampled_domains = Counter()
        for step in range(args.steps_per_epoch):
            indices = rng.choices(train.ids, cum_weights=weights, k=args.batch_questions)
            rows = train.batch(indices)
            if args.domain_mix:
                sampled_domains.update(row["domain"] for row in rows)
            labels = torch.tensor([float(row["correct"]) for row in rows], device=args.device)
            optimizer.zero_grad(set_to_none=True)
            predictions = prediction_logits(model, rows, args.device)
            bce = F.binary_cross_entropy_with_logits(predictions, labels)
            if stage == 1:
                scores = candidate_logits(model, rows, args.device)
                gold = torch.tensor([row["gold_index"] for row in rows], device=args.device)
                # Listwise CE uses exactly the available options for each question.
                ce = F.cross_entropy(pad_sequence(scores, batch_first=True, padding_value=-torch.inf), gold)
                loss = bce + ce
            else:
                brier = (predictions.sigmoid() - labels).square().mean()
                loss = bce + args.brier_weight * brier
            global_step = (epoch - 1) * args.steps_per_epoch + step
            if global_step < warmup_steps:
                current_lr = lr * (global_step + 1) / warmup_steps
            else:
                progress = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                current_lr = min_lr + .5 * (lr - min_lr) * (1 + math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = current_lr
            if not math.isfinite(loss.item()):
                raise ValueError(f"Non-finite training loss in stage {stage} step {global_step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            if (step + 1) % args.log_every == 0:
                print(f"S{stage} EPOCH {epoch} STEP {step + 1}/{args.steps_per_epoch} loss={losses[-1]:.6f}", flush=True)

        report = summarize(
            evaluate(model, val, args.device, args.eval_batch_questions), "confidence", "reranked_index",
        )
        if args.domain_mix and set(report.get("domains", {})) != set(args.domain_mix):
            raise ValueError("Validation cache domains do not match the requested training mix")
        macro = report["domain_macro"] if args.domain_mix else report["macro"]
        score = macro["correctness_accuracy"] + .5 * (macro["auroc"] or 0.0) - .5 * macro["ece"]
        history.append({
            "epoch": epoch, "loss": sum(losses) / len(losses), "seconds": time.monotonic() - start,
            "validation": report, "selection_score": score,
        })
        if args.domain_mix:
            history[-1]["sampled_domains"] = dict(sampled_domains)
        checkpoint = {
            "state_dict": model.state_dict(), "epoch": epoch, "stage": stage, "validation": report,
            "backbone": args.backbone, "variant": "HLAE_gate", "hidden_dim": args.feature_dim,
            "list_lambda": 1.0 if stage == 1 else 0.0,
            "brier_weight": args.brier_weight if stage == 2 else 0.0,
        }
        atomic_save(out / "last.pt", lambda path: torch.save(checkpoint, path))
        if score > best_score:
            atomic_save(out / "best.pt", lambda path: torch.save(checkpoint, path))
            best_score, stale = score, 0
        else:
            stale += 1
        write_json(out / "history.json", history)
        print(f"S{stage} EPOCH {epoch} COMPLETE {json.dumps(macro, sort_keys=True)}", flush=True)
        if stage == 1 and stale >= args.s1_patience:
            break


def fit_blend(stage1, stage2, brier_weight, balance_domains=False):
    if [row["id"] for row in stage1] != [row["id"] for row in stage2]:
        raise ValueError("Validation rows are not aligned across stages")
    x = torch.tensor([row["logit"] for row in stage1], dtype=torch.float64)
    z = torch.tensor([row["logit"] for row in stage2], dtype=torch.float64)
    y = torch.tensor([row["correct"] for row in stage1], dtype=torch.float64)
    if not y.any() or y.all():
        return None
    if balance_domains:
        domains = [row["domain"] for row in stage1]
        counts = Counter(domains)
        weights = torch.tensor([1.0 / (len(counts) * counts[domain]) for domain in domains], dtype=torch.float64)
    else:
        weights = torch.full_like(y, 1.0 / len(y))
    params = torch.tensor([1., 0.], dtype=torch.float64, requires_grad=True)
    solver = torch.optim.LBFGS([params], lr=.5, max_iter=200)

    def closure():
        solver.zero_grad()
        gate = (params[0] * x + params[1]).sigmoid()
        mixed = torch.lerp(x, z, gate)
        bce = F.binary_cross_entropy_with_logits(mixed, y, reduction="none")
        brier = (mixed.sigmoid() - y).square()
        loss = (weights * (bce + brier_weight * brier)).sum()
        loss.backward()
        return loss

    solver.step(closure)
    if not torch.isfinite(params).all():
        raise ValueError("Non-finite validation blend fit")
    return {"alpha": float(params[0]), "beta": float(params[1]), "domain_balanced": balance_domains}


def final_report(stage1, stage2, blend):
    if [row["id"] for row in stage1] != [row["id"] for row in stage2]:
        raise ValueError("Evaluation rows are not aligned across stages")
    rows = []
    for row1, row2 in zip(stage1, stage2):
        row = {
            **row1, "stage2_logit": row2["logit"],
            "stage2_confidence": row2["confidence"], "stage2_candidate_logits": row2["candidate_logits"],
            "stage2_reranked_index": row2["reranked_index"],
        }
        if blend:
            gate = torch.sigmoid(torch.tensor(blend["alpha"] * row1["logit"] + blend["beta"], dtype=torch.float64))
            mixed = row1["logit"] + gate * (row2["logit"] - row1["logit"])
            row["blended_confidence"] = float(mixed.sigmoid())
        rows.append(row)
    report = {
        "ftp": summarize(rows, "ftp"),
        "stage1_last": summarize(rows, "confidence", "reranked_index"),
        "stage2_best": summarize(rows, "stage2_confidence", "stage2_reranked_index"),
    }
    if blend:
        report["blend"] = summarize(rows, "blended_confidence", "reranked_index")
        report["blend"]["rerank_source"] = "stage1_last"
    return report, rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--cache-shard", action="append", type=Path, default=[],
                        help="Additional cache directory containing train/val SQLite files, repeatable")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--feature-dim", default=AF3_DIM, type=int,
                        help="Width of the prompt, projected audio, and letter embeddings")
    parser.add_argument("--backbone", default=AF3_BACKBONE, help="Backbone name recorded in checkpoints")
    parser.add_argument("--letter-embeddings", type=Path,
                        help="Path to the letter embedding tensor (default: CACHE/af3_letter_embs.pt)")
    parser.add_argument("--domain-mix", help="Comma-separated relative weights, e.g. general=.30,speech=.35,qualispeech=.35")
    parser.add_argument("--skip-test", action="store_true", help="Fit and evaluate on training and validation caches only")
    parser.add_argument("--expect-train", type=int, help="Require this many training rows across all cache shards")
    parser.add_argument("--expect-val", type=int, help="Require this many validation rows across all cache shards")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--s1-epochs", default=8, type=int)
    parser.add_argument("--s1-patience", default=4, type=int)
    parser.add_argument("--s2-epochs", default=3, type=int)
    parser.add_argument("--s1-lr", default=3e-4, type=float)
    parser.add_argument("--s2-lr", default=3e-5, type=float)
    parser.add_argument("--brier-weight", default=.5, type=float)
    parser.add_argument("--steps-per-epoch", default=3000, type=int)
    parser.add_argument("--batch-questions", default=8, type=int)
    parser.add_argument("--eval-batch-questions", default=4, type=int)
    parser.add_argument("--log-every", default=250, type=int)
    args = parser.parse_args()
    if args.feature_dim < 1 or not args.backbone.strip():
        parser.error("Specify a positive feature dimension and nonempty backbone name")
    if min(args.s1_epochs, args.s1_patience, args.s2_epochs, args.steps_per_epoch, args.threads,
           args.batch_questions, args.eval_batch_questions, args.log_every) < 1:
        parser.error("Epochs, patience, steps, threads and batch sizes must be positive")
    if not all(math.isfinite(x) for x in (args.s1_lr, args.s2_lr, args.brier_weight)):
        parser.error("Learning rates and Brier weight must be finite")
    if min(args.s1_lr, args.s2_lr) <= 0 or args.brier_weight < 0:
        parser.error("Learning rates must be positive and Brier weight nonnegative")
    if any(count is not None and count < 1 for count in (args.expect_train, args.expect_val)):
        parser.error("Expected split counts must be positive")
    directories = [directory.resolve() for directory in (args.cache, *args.cache_shard)]
    if len(set(directories)) != len(directories):
        parser.error("Each cache directory must be supplied only once")
    if args.domain_mix:
        try:
            entries = [part.strip().split("=", 1) for part in args.domain_mix.split(",")]
            mix = {name.strip(): float(value) for name, value in entries}
            if len(mix) != len(entries) or "" in mix or not all(math.isfinite(v) and v > 0 for v in mix.values()):
                raise ValueError
            total = sum(mix.values())
            if not math.isfinite(total):
                raise ValueError
        except ValueError:
            parser.error("--domain-mix requires unique domain names with finite positive weights")
        args.domain_mix = {name: weight / total for name, weight in mix.items()}
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    with ExitStack() as resources:
        splits = {}
        split_names = ("train", "val") if args.skip_test else ("train", "val", "test")
        for split in split_names:
            paths = [directory / f"{split}.sqlite" for directory in (args.cache, *args.cache_shard)]
            if split == "test":
                paths = [path for path in paths if path.is_file()]
            if not paths:
                raise FileNotFoundError(f"No {split}.sqlite in the requested cache directories")
            caches = []
            for path in paths:
                cache = Cache(path, args.feature_dim)
                resources.callback(cache.close)
                caches.append(cache)
            splits[split] = ShardedCache(caches) if len(caches) > 1 else caches[0]
        for split, expected in (("train", args.expect_train), ("val", args.expect_val)):
            found = len(splits[split].ids)
            if expected is not None and found != expected:
                raise ValueError(f"Incomplete {split} cache: expected {expected} rows, found {found}")
        seen = set()
        for split, cache in splits.items():
            overlap = seen.intersection(cache.ids)
            if overlap:
                raise ValueError(f"Duplicate train/validation/test IDs in {split}: {next(iter(overlap))}")
            seen.update(cache.ids)
        train, val = splits["train"], splits["val"]
        letters_path = args.letter_embeddings or args.cache / "af3_letter_embs.pt"
        letters = torch.load(letters_path, map_location="cpu", weights_only=True)
        args.output.mkdir(parents=True, exist_ok=True)
        if (args.output / "s1").exists() or (args.output / "s2").exists():
            raise ValueError(f"Existing training outputs in {args.output}; select a fresh output directory")
        mean, std, domains = train_statistics(train)
        if args.domain_mix:
            s1_weights = list(accumulate(domain_weights(domains, args.domain_mix)))
        else:
            s1_weights = None
        model = AttentionAudioHead(letters, mean, std, feature_dim=args.feature_dim).to(args.device)
        configuration = {
            **vars(args), "cache": str(args.cache), "output": str(args.output),
            "cache_shard": [str(directory) for directory in args.cache_shard],
            "letter_embeddings": str(letters_path),
        }
        configuration.update({
            "split_counts": {name: len(cache.ids) for name, cache in splits.items()},
            "sampling": (
                "fixed domain mixture with uniform within-domain Stage I and difficulty-weighted within-domain Stage II"
                if args.domain_mix else "uniform questions in Stage I, fixed difficulty in Stage II"
            ),
            "s2_weight": "1 + 1.5 * min(abs(p_s1_last - y), 0.75), fixed from training split",
            "stage2_initialization": "s1/last.pt",
            "max_options": MAX_OPTIONS,
        })
        if args.domain_mix:
            configuration["train_domain_counts"] = dict(Counter(domains))
        write_json(args.output / "configuration.json", configuration)
        print("DATA_LOADED", {name: len(cache.ids) for name, cache in splits.items()}, flush=True)
        fit(args, model, train, val, stage=1, weights=s1_weights)
        validation_s1 = evaluate(model, val, args.device, args.eval_batch_questions)
        raw_weights = difficulty_weights(model, train, args.device, args.eval_batch_questions)
        if args.domain_mix:
            raw_weights = domain_weights(domains, args.domain_mix, raw_weights)
        weights = list(accumulate(raw_weights))
        fit(args, model, train, val, stage=2, weights=weights)
        stage2_state = torch.load(args.output / "s2" / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(stage2_state["state_dict"])
        validation_s2 = evaluate(model, val, args.device, args.eval_batch_questions)
        blend = fit_blend(validation_s1, validation_s2, args.brier_weight, balance_domains=bool(args.domain_mix))
        write_json(args.output / "blend.json", blend)
        val_report, val_predictions = final_report(validation_s1, validation_s2, blend)
        write_jsonl(args.output / "val_predictions.jsonl", val_predictions)
        reports = {"validation": val_report}
        if not args.skip_test:
            test = splits["test"]
            test_s2 = evaluate(model, test, args.device, args.eval_batch_questions)
            stage1_state = torch.load(args.output / "s1" / "last.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(stage1_state["state_dict"])
            test_s1 = evaluate(model, test, args.device, args.eval_batch_questions)
            reports["test"], test_predictions = final_report(test_s1, test_s2, blend)
            write_jsonl(args.output / "test_predictions.jsonl", test_predictions)
        write_json(args.output / "metrics.json", reports)
        print("TRAIN_AND_VALIDATION_COMPLETE" if args.skip_test else "TRAIN_AND_TEST_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
