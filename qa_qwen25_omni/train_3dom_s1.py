"""Pure Stage-1 3-domain balanced training:
- general:     open38k train35k (34,887)       -> val_general (val3k, 3,000)
- mmsu_speech: 5-dataset speech MCQs (18,000)  -> val_speech  (1,500)
- qualispeech: full QualiSpeech train (73,906) -> val_qs      (3,500 stratified)
Total training pool: 126,793 questions. Zero test leakage.
"""
import argparse
import gzip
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
sys.path.insert(0, str(EXP_ROOT / "qs_full_exp"))
import train_abcd_val3k as base
from train_qs_full import FastShardCache, MultiFeatureCache


def three_domain_weights(cache: MultiFeatureCache, w_gen: float, w_sp: float, w_qs: float) -> list[float]:
    tot = w_gen + w_sp + w_qs
    ratios = {"general": w_gen / tot, "speech": w_sp / tot, "qualispeech": w_qs / tot}
    counts = {d: len(cache.domain_ids[d]) for d in ratios}
    return [ratios[cache.domain_of[rid]] / max(1, counts[cache.domain_of[rid]]) for rid in cache.ids]


def summarize_triple(rep_gen: dict, rep_sp: dict, rep_qs: dict) -> dict:
    def enrich(m):
        cr = m.get("correct_recall") or 0.0
        er = m.get("error_recall") or 0.0
        return {
            "auroc": m["candidate_auroc"],
            "bin_auroc": 0.5 * (cr + er),
            "accuracy": m["accuracy"],
            "ece": m["ece"],
            "brier": m["brier"],
            "rerank_accuracy": m["rerank_accuracy"],
        }
    mg, ms, mq = enrich(rep_gen["macro"]), enrich(rep_sp["macro"]), enrich(rep_qs["macro"])
    combo = {k: (mg[k] + ms[k] + mq[k]) / 3.0 for k in mg}
    return {"general": mg, "speech": ms, "qualispeech": mq, "combo": combo}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-cache", type=Path, required=True)
    ap.add_argument("--gen-manifest", type=Path, required=True)
    ap.add_argument("--gen-train-allowlist", type=Path, required=True)
    ap.add_argument("--gen-val-allowlist", type=Path, required=True)
    ap.add_argument("--sp-train-cache", type=Path, required=True)
    ap.add_argument("--sp-train-manifest", type=Path, required=True)
    ap.add_argument("--sp-val-cache", type=Path, required=True)
    ap.add_argument("--sp-val-manifest", type=Path, required=True)
    ap.add_argument("--qs-train-cache", type=Path, required=True)
    ap.add_argument("--qs-train-manifest", type=Path, required=True)
    ap.add_argument("--qs-val-cache", type=Path, required=True)
    ap.add_argument("--qs-val-manifest", type=Path, required=True)
    ap.add_argument("--qs-val-allowlist", type=Path, required=True)
    ap.add_argument("--cache-stats", type=Path, required=True)
    ap.add_argument("--head-source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mix", type=str, default="0.35,0.30,0.35", help="general,speech,qualispeech ratios")
    ap.add_argument("--steps-per-epoch", type=int, default=3000)
    ap.add_argument("--batch-questions", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bce-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--io-workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    w_gen, w_sp, w_qs = [float(x) for x in args.mix.split(",")]
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng = random.Random(args.seed)

    gen_tr = FastShardCache(args.gen_cache, args.gen_manifest, id_allowlist=args.gen_train_allowlist)
    sp_tr = FastShardCache(args.sp_train_cache, args.sp_train_manifest)
    qs_tr = FastShardCache(args.qs_train_cache, args.qs_train_manifest)
    train_cache = MultiFeatureCache([("general", gen_tr), ("speech", sp_tr), ("qualispeech", qs_tr)])

    val_gen = FastShardCache(args.gen_cache, args.gen_manifest, id_allowlist=args.gen_val_allowlist)
    val_sp = FastShardCache(args.sp_val_cache, args.sp_val_manifest)
    val_qs = FastShardCache(args.qs_val_cache, args.qs_val_manifest, id_allowlist=args.qs_val_allowlist)

    print(
        f"DATA_LOADED train: gen={len(gen_tr)} sp={len(sp_tr)} qs={len(qs_tr)} total={len(train_cache)} "
        f"| val: gen={len(val_gen)} sp={len(val_sp)} qs={len(val_qs)} | mix={args.mix}",
        flush=True,
    )

    model = base.load_head(args.head_source, args.device, None)
    part = json.loads(gzip.open(args.cache_stats / "train-0.json.gz", "rt").read())
    n_tok = max(1, int(part["token_count"]))
    mean = torch.tensor(part["sum"], dtype=torch.float64) / n_tok
    var = (torch.tensor(part["sumsq"], dtype=torch.float64) / n_tok - mean.square()).clamp_min(1e-6)
    std = var.sqrt()
    model.selected_mean.copy_(mean[0].float().to(args.device))
    model.selected_std.copy_(std[0].float().to(args.device))
    model.top4_mean.copy_(mean[1:5].float().to(args.device))
    model.top4_std.copy_(std[1:5].float().to(args.device))

    weights = three_domain_weights(train_cache, w_gen, w_sp, w_qs)
    cumulative_weights = list(accumulate(weights))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    head_sha = base.sha256(args.head_source)
    steps = args.steps_per_epoch
    total_opt_steps = max(1, args.epochs * steps)
    warmup_steps = max(1, int(0.05 * total_opt_steps))
    min_lr = args.lr * 0.05

    history, best_score, best_epoch, stale = [], None, 0, 0

    def save_ckpt(path: Path, epoch: int, tri: dict):
        base.atomic_save({
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "stage": 1,
            "variant": "HLAE",
            "list_lambda": 1.0,
            "head_source_sha256": head_sha,
            "mix": args.mix,
            "validation": tri,
            "history": history,
        }, path)

    for epoch in range(1, args.epochs + 1):
        if stale >= args.patience:
            print(f"EARLY_STOP at epoch {epoch} (stale={stale})", flush=True)
            break
        t0 = time.monotonic()
        model.train()
        seen = {"general": 0, "speech": 0, "qualispeech": 0}
        bce_sum = ce_sum = 0.0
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

            if args.bce_only:
                loss = bce_vals.mean()
                ce_vals = torch.zeros_like(bce_vals)
            else:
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
                loss = bce_vals.mean() + ce_vals.mean()

            cur_opt = (epoch - 1) * steps + step
            if cur_opt < warmup_steps:
                cur_lr = args.lr * (cur_opt + 1) / warmup_steps
            else:
                prog = min(1.0, (cur_opt - warmup_steps) / max(1, total_opt_steps - warmup_steps))
                cur_lr = min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bce_sum += float(bce_vals.detach().sum())
            ce_sum += float(ce_vals.detach().sum())
            for rid in selected_ids:
                seen[train_cache.domain_of[rid]] += 1

        rep_gen = base.evaluate(model, val_gen, None, args.device, workers=args.io_workers)
        rep_sp = base.evaluate(model, val_sp, None, args.device, workers=args.io_workers)
        rep_qs = base.evaluate(model, val_qs, None, args.device, workers=args.io_workers)
        tri = summarize_triple(rep_gen, rep_sp, rep_qs)
        dt = time.monotonic() - t0
        rec = {"epoch": epoch, "seconds": round(dt, 1), "seen": seen, **tri}
        history.append(rec)
        base.write_json(args.output / "history.json", history)
        save_ckpt(args.output / "last.pt", epoch, tri)

        # Select by balanced accuracy@0.5 + AUROC - ECE across all 3 domains
        score = tri["combo"]["accuracy"] + 0.5 * tri["combo"]["auroc"] - 0.5 * tri["combo"]["ece"]
        is_best = best_score is None or score > best_score
        if is_best:
            best_score = score
            best_epoch = epoch
            stale = 0
            save_ckpt(args.output / "best.pt", epoch, tri)
        else:
            stale += 1

        print(
            f"EPOCH {epoch} ({dt:.1f}s) | "
            f"gen: acc={tri['general']['accuracy']:.4f} ece={tri['general']['ece']:.4f} auc={tri['general']['auroc']:.4f} | "
            f"sp: acc={tri['speech']['accuracy']:.4f} ece={tri['speech']['ece']:.4f} auc={tri['speech']['auroc']:.4f} | "
            f"qs: acc={tri['qualispeech']['accuracy']:.4f} ece={tri['qualispeech']['ece']:.4f} auc={tri['qualispeech']['auroc']:.4f} | "
            f"combo: acc={tri['combo']['accuracy']:.4f} ece={tri['combo']['ece']:.4f} brier={tri['combo']['brier']:.4f} auc={tri['combo']['auroc']:.4f} best={is_best}",
            flush=True,
        )

    print(f"TRAIN_COMPLETE best_epoch={best_epoch} best_score={best_score:.4f}", flush=True)
    train_cache.close()
    val_gen.close()
    val_sp.close()
    val_qs.close()


if __name__ == "__main__":
    main()
