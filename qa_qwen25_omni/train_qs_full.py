"""Two-stage domain-balanced training on open38k (train35k) + full QualiSpeech train (73,906).

Zero test leakage:
- Train: train35k (34,887) + QualiSpeech train (73,906) = 108,793 questions
- Val:   val3k (3,000, MMAU/MMSU general proxy) + QualiSpeech val (3,500 stratified)
"""
import argparse
import gzip
import hashlib
import io
import json
import math
import random
import sys
import time
from itertools import accumulate
from pathlib import Path

import torch
import torch.nn as nn

EXP_ROOT = Path("/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp")
sys.path.insert(0, str(EXP_ROOT / "val3k_exp"))
import train_abcd_val3k as base


class FastShardCache:
    """Instant-startup SQLite shard reader using manifest + extract_abcd_e2e.py's sha256[:8] sharding."""

    def __init__(self, directory: Path, manifest: Path, id_allowlist: Path | None = None):
        import re, sqlite3
        self.directory = Path(directory).resolve()
        self.files = sorted(self.directory.glob("features-*-of-*.sqlite"))
        if not self.files:
            raise FileNotFoundError(f"No shards in {self.directory}")
        total = len(self.files)
        self.dbs, self.metadata = [], []
        expected_counts = {}
        msha = base.sha256(manifest)
        for idx, path in enumerate(self.files):
            m = re.fullmatch(r"features-(\d+)-of-(\d+)\.sqlite", path.name)
            assert m and int(m[1]) == idx and int(m[2]) == total, f"Bad shard name: {path.name}"
            db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA cache_size=-2048")
            self.dbs.append(db)
            md = dict(db.execute("SELECT key,value FROM metadata"))
            assert json.loads(md.get("complete", "false")) is True, f"Incomplete shard: {path}"
            assert json.loads(md["manifest_sha256"]) == msha, f"Manifest mismatch: {path}"
            expected_counts[idx] = int(json.loads(md["records"]))
            self.metadata.append({"file": path.name, "metadata": md})

        refs = {}
        shard_counts = {i: 0 for i in range(total)}
        with Path(manifest).open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rid = json.loads(line)["id"]
                key = hashlib.sha256(rid.encode("utf-8")).hexdigest()
                shard = int(key[:8], 16) % total
                refs[rid] = (shard, key)
                shard_counts[shard] += 1
        assert shard_counts == expected_counts, f"Shard count mismatch: {shard_counts} vs {expected_counts}"

        if id_allowlist is not None:
            allowed = [l.strip() for l in Path(id_allowlist).read_text(encoding="utf-8").splitlines() if l.strip()]
            self.ids = sorted(allowed)
        else:
            self.ids = sorted(refs)
        self.refs = {rid: refs[rid] for rid in self.ids}
        self.identity = hashlib.sha256(json.dumps({"msha": msha, "n": len(self.ids)}).encode()).hexdigest()

    def __len__(self):
        return len(self.ids)

    def get(self, identifier, connections=None):
        index, key = self.refs[identifier]
        db = self.dbs[index] if connections is None else connections[index]
        payload = db.execute("SELECT payload FROM samples WHERE key=?", (key,)).fetchone()
        if payload is None:
            raise KeyError(identifier)
        row = torch.load(io.BytesIO(payload[0]), map_location="cpu", weights_only=False)
        base.validate_row(row)
        return row

    def close(self):
        for db in self.dbs:
            db.close()


class MultiFeatureCache:
    """Combines multiple FastShardCaches without copying SQLite files."""

    def __init__(self, named_caches: list[tuple[str, FastShardCache]]):
        self.named_caches = named_caches
        self.files = []
        self.dbs = []
        self.refs = {}
        self.ids = []
        self.domain_of = {}
        self.domain_ids = {}
        offset = 0
        for dname, fc in named_caches:
            self.files.extend(fc.files)
            self.dbs.extend(fc.dbs)
            d_ids = []
            for rid in fc.ids:
                if rid in self.refs:
                    raise ValueError(f"Duplicate id across caches: {rid}")
                idx, key = fc.refs[rid]
                self.refs[rid] = (offset + idx, key)
                self.ids.append(rid)
                self.domain_of[rid] = dname
                d_ids.append(rid)
            self.domain_ids[dname] = d_ids
            offset += len(fc.dbs)
        self.identity = hashlib.sha256(
            json.dumps([[n, fc.identity] for n, fc in named_caches]).encode()
        ).hexdigest()

    def __len__(self):
        return len(self.ids)

    def get(self, identifier, connections=None):
        index, key = self.refs[identifier]
        db = self.dbs[index] if connections is None else connections[index]
        payload = db.execute("SELECT payload FROM samples WHERE key=?", (key,)).fetchone()
        if payload is None:
            raise KeyError(identifier)
        row = torch.load(io.BytesIO(payload[0]), map_location="cpu", weights_only=False)
        base.validate_row(row)
        return row

    def close(self):
        for _, fc in self.named_caches:
            fc.close()


def domain_balanced_weights(
    cache: MultiFeatureCache,
    qs_ratio: float,
    raw_weights: list[float] | None = None,
    labels: list[int] | None = None,
    prior_preserving: bool = False,
) -> list[float]:
    if raw_weights is None:
        raw_weights = [1.0] * len(cache.ids)
    if qs_ratio < 0 and not prior_preserving:
        return raw_weights
    if not prior_preserving or labels is None:
        sum_gen = sum(w for rid, w in zip(cache.ids, raw_weights) if cache.domain_of[rid] == "general")
        sum_qs = sum(w for rid, w in zip(cache.ids, raw_weights) if cache.domain_of[rid] == "qualispeech")
        scale_gen = (1.0 - qs_ratio) / max(sum_gen, 1e-12)
        scale_qs = qs_ratio / max(sum_qs, 1e-12)
        return [
            w * (scale_qs if cache.domain_of[rid] == "qualispeech" else scale_gen)
            for rid, w in zip(cache.ids, raw_weights)
        ]

    # Class-prior-preserving per-domain normalization:
    # For each domain d and class y in {0, 1}, normalize raw_weights within (d, y)
    # so that P_sampled(y=1 | d) == P_true(y=1 | d) and P_sampled(d) == R_d.
    n_total = len(cache.ids)
    dom_counts = {"general": [0, 0], "qualispeech": [0, 0]}
    dom_wsums = {"general": [0.0, 0.0], "qualispeech": [0.0, 0.0]}
    for rid, w, y in zip(cache.ids, raw_weights, labels):
        d = cache.domain_of[rid]
        dom_counts[d][y] += 1
        dom_wsums[d][y] += w

    ratios = {}
    if qs_ratio < 0:
        ratios["general"] = sum(dom_counts["general"]) / n_total
        ratios["qualispeech"] = sum(dom_counts["qualispeech"]) / n_total
    else:
        ratios["general"] = 1.0 - qs_ratio
        ratios["qualispeech"] = qs_ratio

    scales = {}
    for d in ("general", "qualispeech"):
        n_d = max(1, dom_counts[d][0] + dom_counts[d][1])
        p_pos = dom_counts[d][1] / n_d
        p_neg = dom_counts[d][0] / n_d
        scales[(d, 1)] = ratios[d] * p_pos / max(dom_wsums[d][1], 1e-12)
        scales[(d, 0)] = ratios[d] * p_neg / max(dom_wsums[d][0], 1e-12)
        print(
            f"PRIOR_PRESERVING domain={d} R={ratios[d]:.3f} P_true(y=1)={p_pos:.4f} "
            f"(pos={dom_counts[d][1]}, neg={dom_counts[d][0]})",
            flush=True,
        )
    out = [w * scales[(cache.domain_of[rid], y)] for rid, w, y in zip(cache.ids, raw_weights, labels)]
    return out


def compute_capped_raw_weights(model, cache: MultiFeatureCache, device: str, lam: float, cap: float, batch_size: int = 32, workers: int = 2):
    model.eval()
    requests = [(cache.ids[i:i + batch_size], None) for i in range(0, len(cache.ids), batch_size)]
    raw_weights, labels = [], []
    t0 = time.monotonic()
    with torch.no_grad():
        for step, (ids, _state, rows) in enumerate(base.read_batches(cache, requests, workers), 1):
            logits = model(*base.make_multi_batch(
                [r["prediction_b"] for r in rows],
                [r["e"] for r in rows],
                [r["prompt_h"] for r in rows],
                [r.get("prediction_index") for r in rows],
                device,
            ))
            probs = torch.sigmoid(logits).detach().cpu().tolist()
            for r, p in zip(rows, probs):
                yi = int(r["correct"])
                err = abs(float(p) - float(yi))
                raw_weights.append(1.0 + lam * min(err, cap))
                labels.append(yi)
            if step % 500 == 0 or step == len(requests):
                print(f"WEIGHT_SCAN {len(raw_weights)}/{len(cache.ids)} ({time.monotonic()-t0:.1f}s)", flush=True)
    return raw_weights, labels


def summarize_dual(rep_gen: dict, rep_qs: dict) -> dict:
    mg_raw, mq_raw = rep_gen["macro"], rep_qs["macro"]
    def enrich(m):
        cr = m.get("correct_recall") or 0.0
        er = m.get("error_recall") or 0.0
        return {**m, "auroc": m["candidate_auroc"], "bin_auroc": 0.5 * (cr + er)}
    mg, mq = enrich(mg_raw), enrich(mq_raw)
    combo = {
        "auroc": 0.5 * (mg["auroc"] + mq["auroc"]),
        "bin_auroc": 0.5 * (mg["bin_auroc"] + mq["bin_auroc"]),
        "accuracy": 0.5 * (mg["accuracy"] + mq["accuracy"]),
        "ece": 0.5 * (mg["ece"] + mq["ece"]),
        "brier": 0.5 * (mg["brier"] + mq["brier"]),
        "rerank_accuracy": 0.5 * (mg["rerank_accuracy"] + mq["rerank_accuracy"]),
    }
    return {"general": mg, "qualispeech": mq, "combo": combo}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-cache", type=Path, required=True)
    ap.add_argument("--gen-manifest", type=Path, required=True)
    ap.add_argument("--gen-train-allowlist", type=Path, required=True)
    ap.add_argument("--gen-val-allowlist", type=Path, required=True)
    ap.add_argument("--qs-train-cache", type=Path, required=True)
    ap.add_argument("--qs-train-manifest", type=Path, required=True)
    ap.add_argument("--qs-val-cache", type=Path, required=True)
    ap.add_argument("--qs-val-manifest", type=Path, required=True)
    ap.add_argument("--qs-val-allowlist", type=Path, required=True)
    ap.add_argument("--cache-stats", type=Path, required=True)
    ap.add_argument("--head-source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--initial-checkpoint", type=Path, default=None)
    ap.add_argument("--qs-mix-ratio", type=float, default=0.35)
    ap.add_argument("--steps-per-epoch", type=int, default=2200)
    ap.add_argument("--batch-questions", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-lambda", type=float, default=1.5)
    ap.add_argument("--weight-cap", type=float, default=0.75)
    ap.add_argument("--prior-preserving", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--io-workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = random.Random(args.seed)

    gen_train_fc = FastShardCache(args.gen_cache, args.gen_manifest, id_allowlist=args.gen_train_allowlist)
    qs_train_fc = FastShardCache(args.qs_train_cache, args.qs_train_manifest)
    train_cache = MultiFeatureCache([("general", gen_train_fc), ("qualispeech", qs_train_fc)])

    val_gen_fc = FastShardCache(args.gen_cache, args.gen_manifest, id_allowlist=args.gen_val_allowlist)
    val_qs_fc = FastShardCache(args.qs_val_cache, args.qs_val_manifest, id_allowlist=args.qs_val_allowlist)

    print(
        f"DATA_LOADED train_gen={len(gen_train_fc)} train_qs={len(qs_train_fc)} total={len(train_cache)} "
        f"| val_gen={len(val_gen_fc)} val_qs={len(val_qs_fc)} | qs_mix_ratio={args.qs_mix_ratio}",
        flush=True,
    )

    model = base.load_head(args.head_source, args.device, args.initial_checkpoint)
    if args.stage == 1:
        part = json.loads(gzip.open(args.cache_stats / "train-0.json.gz", "rt").read())
        n_tok = max(1, int(part["token_count"]))
        mean = torch.tensor(part["sum"], dtype=torch.float64) / n_tok
        var = (torch.tensor(part["sumsq"], dtype=torch.float64) / n_tok - mean.square()).clamp_min(1e-6)
        std = var.sqrt()
        model.selected_mean.copy_(mean[0].float().to(args.device))
        model.selected_std.copy_(std[0].float().to(args.device))
        model.top4_mean.copy_(mean[1:5].float().to(args.device))
        model.top4_std.copy_(std[1:5].float().to(args.device))
        print("NORMALIZERS_LOADED_FROM_CACHE_STATS", mean.tolist(), std.tolist(), flush=True)

    raw_weights, weight_labels = None, None
    if args.stage == 2:
        assert args.initial_checkpoint is not None
        raw_weights, weight_labels = compute_capped_raw_weights(
            model, train_cache, args.device, args.weight_lambda, args.weight_cap,
            batch_size=32, workers=args.io_workers,
        )
    weights = domain_balanced_weights(
        train_cache, args.qs_mix_ratio, raw_weights, weight_labels,
        prior_preserving=args.prior_preserving,
    )
    cumulative_weights = list(accumulate(weights))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    head_sha = base.sha256(args.head_source)
    init_sha = base.sha256(args.initial_checkpoint) if args.initial_checkpoint else None
    steps = args.steps_per_epoch

    history = []
    best_score = None
    best_epoch = 0
    stale = 0

    def save_ckpt(path: Path, epoch: int, dual: dict):
        base.atomic_save({
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "stage": args.stage,
            "variant": "HLAE",
            "list_lambda": 1.0,
            "head_source_sha256": head_sha,
            "initial_checkpoint_sha256": init_sha,
            "qs_mix_ratio": args.qs_mix_ratio,
            "validation": dual,
            "history": history,
        }, path)

    if args.stage == 2:
        rep_gen = base.evaluate(model, val_gen_fc, None, args.device, workers=args.io_workers)
        rep_qs = base.evaluate(model, val_qs_fc, None, args.device, workers=args.io_workers)
        dual0 = summarize_dual(rep_gen, rep_qs)
        history.append({"epoch": 0, **dual0})
        print(
            f"EPOCH 0 (init) | gen: auroc={dual0['general']['auroc']:.4f} acc={dual0['general']['accuracy']:.4f} ece={dual0['general']['ece']:.4f} rerank={dual0['general']['rerank_accuracy']:.4f} "
            f"| qs: auroc={dual0['qualispeech']['auroc']:.4f} acc={dual0['qualispeech']['accuracy']:.4f} ece={dual0['qualispeech']['ece']:.4f} "
            f"| combo: auroc={dual0['combo']['auroc']:.4f} acc={dual0['combo']['accuracy']:.4f} ece={dual0['combo']['ece']:.4f}",
            flush=True,
        )
        best_score = dual0["combo"]["auroc"] - 0.5 * dual0["combo"]["ece"]
        save_ckpt(args.output / "best.pt", 0, dual0)

    total_opt_steps = max(1, args.epochs * steps)
    warmup_steps = max(1, int(0.05 * total_opt_steps))
    min_lr = args.lr * 0.05

    for epoch in range(1, args.epochs + 1):
        if args.stage == 1 and stale >= args.patience:
            print(f"EARLY_STOP at epoch {epoch} (stale={stale})", flush=True)
            break
        t0 = time.monotonic()
        model.train()
        bce_sum = ce_sum = 0.0
        n_gen_seen = n_qs_seen = 0
        batches = base.training_batches(
            train_cache, cumulative_weights, rng, steps, args.batch_questions,
            args.io_workers, 0, args.output / "io_bench.json",
        )
        for step, (selected_ids, sampled_state, selected_rows) in enumerate(batches):
            rng.setstate(sampled_state)
            optimizer.zero_grad(set_to_none=True)
            batch_prompts = [row["prompt_h"] for row in selected_rows]
            pred_logits = model(*base.make_multi_batch(
                [row["prediction_b"] for row in selected_rows],
                [row["e"] for row in selected_rows],
                batch_prompts,
                [row.get("prediction_index") for row in selected_rows],
                args.device,
            ))
            labels = torch.tensor([float(row["correct"]) for row in selected_rows], device=args.device)
            bce_vals = nn.functional.binary_cross_entropy_with_logits(pred_logits, labels, reduction="none")

            cand_f, cand_a, cand_p, cand_o, cand_c = [], [], [], [], []
            for row, ph in zip(selected_rows, batch_prompts):
                cand_f.extend(row["b"])
                cand_a.extend([row["e"]] * len(row["b"]))
                cand_p.extend([ph] * len(row["b"]))
                cand_o.extend(range(len(row["b"])))
                cand_c.append(len(row["b"]))
            cand_logits = model(*base.make_multi_batch(cand_f, cand_a, cand_p, cand_o, args.device))
            ce_vals = []
            off = 0
            for row, sz in zip(selected_rows, cand_c):
                ce_vals.append(nn.functional.cross_entropy(
                    cand_logits[off:off + sz][None],
                    torch.tensor([row["gold_index"]], device=args.device),
                ))
                off += sz
            ce_vals = torch.stack(ce_vals)

            cur_opt = (epoch - 1) * steps + step
            if cur_opt < warmup_steps:
                cur_lr = args.lr * (cur_opt + 1) / warmup_steps
            else:
                prog = min(1.0, (cur_opt - warmup_steps) / max(1, total_opt_steps - warmup_steps))
                cur_lr = min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            (bce_vals.mean() + ce_vals.mean()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bce_sum += float(bce_vals.detach().sum())
            ce_sum += float(ce_vals.detach().sum())
            for rid in selected_ids:
                if train_cache.domain_of[rid] == "qualispeech":
                    n_qs_seen += 1
                else:
                    n_gen_seen += 1

        rep_gen = base.evaluate(model, val_gen_fc, None, args.device, workers=args.io_workers)
        rep_qs = base.evaluate(model, val_qs_fc, None, args.device, workers=args.io_workers)
        dual = summarize_dual(rep_gen, rep_qs)
        dt = time.monotonic() - t0
        rec = {
            "epoch": epoch,
            "seconds": round(dt, 1),
            "bce": round(bce_sum / max(1, n_gen_seen + n_qs_seen), 4),
            "ce": round(ce_sum / max(1, n_gen_seen + n_qs_seen), 4),
            "n_gen": n_gen_seen,
            "n_qs": n_qs_seen,
            **dual,
        }
        history.append(rec)
        base.write_json(args.output / "history.json", history)
        save_ckpt(args.output / "last.pt", epoch, dual)

        score = dual["combo"]["bin_auroc"] + 0.5 * dual["combo"]["auroc"] - 0.5 * dual["combo"]["ece"]
        is_best = best_score is None or score > best_score
        if is_best:
            best_score = score
            best_epoch = epoch
            stale = 0
            save_ckpt(args.output / "best.pt", epoch, dual)
        else:
            stale += 1

        print(
            f"EPOCH {epoch} ({dt:.1f}s, gen={n_gen_seen} qs={n_qs_seen}) | "
            f"gen: bin={dual['general']['bin_auroc']:.4f} auc={dual['general']['auroc']:.4f} acc={dual['general']['accuracy']:.4f} ece={dual['general']['ece']:.4f} brier={dual['general']['brier']:.4f} | "
            f"qs: bin={dual['qualispeech']['bin_auroc']:.4f} auc={dual['qualispeech']['auroc']:.4f} acc={dual['qualispeech']['accuracy']:.4f} ece={dual['qualispeech']['ece']:.4f} brier={dual['qualispeech']['brier']:.4f} | "
            f"combo: bin={dual['combo']['bin_auroc']:.4f} auc={dual['combo']['auroc']:.4f} ece={dual['combo']['ece']:.4f} best={is_best}",
            flush=True,
        )

    print(f"TRAIN_COMPLETE best_epoch={best_epoch} best_score={best_score:.4f}", flush=True)
    train_cache.close()
    val_gen_fc.close()
    val_qs_fc.close()


if __name__ == "__main__":
    main()
