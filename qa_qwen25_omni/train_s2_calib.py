"""Stage-2 Calibration-Only Fine-Tuning (NO CE loss):
Starts from Stage-1 checkpoint (s1_m30_35_35/last.pt), uses capped error resampling
w_i = 1 + lam * min(|c_i - y_i|, cap) (3-domain balanced 30:35:35),
and optimizes ONLY classification/calibration loss: BCE or BCE + brier_weight * Brier.
"""
import argparse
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
sys.path.insert(0, str(EXP_ROOT / "mmsu_speech_exp"))
import train_abcd_val3k as base
from train_qs_full import FastShardCache, MultiFeatureCache
from train_3dom_s1 import summarize_triple


def compute_capped_weights(model, cache: MultiFeatureCache, w_gen: float, w_sp: float, w_qs: float,
                           device: str, lam: float, cap: float, batch_size: int = 32, workers: int = 2):
    model.eval()
    requests = [(cache.ids[i:i + batch_size], None) for i in range(0, len(cache.ids), batch_size)]
    raw_weights = []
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
                yi = float(r["correct"])
                raw_weights.append(1.0 + lam * min(abs(float(p) - yi), cap))
            if step % 500 == 0 or step == len(requests):
                print(f"WEIGHT_SCAN {len(raw_weights)}/{len(cache.ids)} ({time.monotonic()-t0:.1f}s)", flush=True)

    tot = w_gen + w_sp + w_qs
    ratios = {"general": w_gen / tot, "speech": w_sp / tot, "qualispeech": w_qs / tot}
    dom_sums = {d: 0.0 for d in ratios}
    for rid, w in zip(cache.ids, raw_weights):
        dom_sums[cache.domain_of[rid]] += w
    return [w * ratios[cache.domain_of[rid]] / max(dom_sums[cache.domain_of[rid]], 1e-12)
            for rid, w in zip(cache.ids, raw_weights)]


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
    ap.add_argument("--head-source", type=Path, required=True)
    ap.add_argument("--initial-checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mix", type=str, default="0.30,0.35,0.35")
    ap.add_argument("--steps-per-epoch", type=int, default=3000)
    ap.add_argument("--batch-questions", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-lambda", type=float, default=1.5)
    ap.add_argument("--weight-cap", type=float, default=0.75)
    ap.add_argument("--brier-weight", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--io-workers", type=int, default=2)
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
        f"S2_CALIB_LOADED total={len(train_cache)} | mix={args.mix} | brier_weight={args.brier_weight} | lr={args.lr}",
        flush=True,
    )

    model = base.load_head(args.head_source, args.device, args.initial_checkpoint)
    weights = compute_capped_weights(
        model, train_cache, w_gen, w_sp, w_qs, args.device,
        args.weight_lambda, args.weight_cap, batch_size=32, workers=args.io_workers,
    )
    cumulative_weights = list(accumulate(weights))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    head_sha = base.sha256(args.head_source)
    steps = args.steps_per_epoch
    total_opt_steps = max(1, args.epochs * steps)
    warmup_steps = max(1, int(0.05 * total_opt_steps))
    min_lr = args.lr * 0.05

    history, best_score, best_epoch = [], None, 0

    def save_ckpt(path: Path, epoch: int, tri: dict):
        base.atomic_save({
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "stage": 2,
            "variant": "HLAE_S2_CALIB_NOCE",
            "brier_weight": args.brier_weight,
            "head_source_sha256": head_sha,
            "mix": args.mix,
            "validation": tri,
            "history": history,
        }, path)

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        batches = base.training_batches(
            train_cache, cumulative_weights, rng, steps, args.batch_questions,
            args.io_workers, 0, args.output / "io_bench.json",
        )
        for step, (selected_ids, sampled_state, selected_rows) in enumerate(batches):
            rng.setstate(sampled_state)
            optimizer.zero_grad(set_to_none=True)
            pred_logits = model(*base.make_multi_batch(
                [row["prediction_b"] for row in selected_rows],
                [row["e"] for row in selected_rows],
                [row["prompt_h"] for row in selected_rows],
                [row.get("prediction_index") for row in selected_rows],
                args.device,
            ))
            labels = torch.tensor([float(row["correct"]) for row in selected_rows], device=args.device)
            bce = nn.functional.binary_cross_entropy_with_logits(pred_logits, labels)
            if args.brier_weight > 0:
                probs = torch.sigmoid(pred_logits)
                brier = ((probs - labels) ** 2).mean()
                loss = bce + args.brier_weight * brier
            else:
                loss = bce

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

        rep_gen = base.evaluate(model, val_gen, None, args.device, workers=args.io_workers)
        rep_sp = base.evaluate(model, val_sp, None, args.device, workers=args.io_workers)
        rep_qs = base.evaluate(model, val_qs, None, args.device, workers=args.io_workers)
        tri = summarize_triple(rep_gen, rep_sp, rep_qs)
        dt = time.monotonic() - t0
        history.append({"epoch": epoch, "seconds": round(dt, 1), **tri})
        base.write_json(args.output / "history.json", history)
        save_ckpt(args.output / "last.pt", epoch, tri)

        score = tri["combo"]["accuracy"] + 0.5 * tri["combo"]["auroc"] - 0.5 * tri["combo"]["ece"]
        is_best = best_score is None or score > best_score
        if is_best:
            best_score = score
            best_epoch = epoch
            save_ckpt(args.output / "best.pt", epoch, tri)

        print(
            f"EPOCH {epoch} ({dt:.1f}s) | "
            f"gen: acc={tri['general']['accuracy']:.4f} ece={tri['general']['ece']:.4f} auc={tri['general']['auroc']:.4f} | "
            f"sp: acc={tri['speech']['accuracy']:.4f} ece={tri['speech']['ece']:.4f} auc={tri['speech']['auroc']:.4f} | "
            f"qs: acc={tri['qualispeech']['accuracy']:.4f} ece={tri['qualispeech']['ece']:.4f} auc={tri['qualispeech']['auroc']:.4f} | "
            f"combo: acc={tri['combo']['accuracy']:.4f} ece={tri['combo']['ece']:.4f} brier={tri['combo']['brier']:.4f} auc={tri['combo']['auroc']:.4f} best={is_best}",
            flush=True,
        )

    print(f"S2_CALIB_COMPLETE best_epoch={best_epoch} best_score={best_score:.4f}", flush=True)
    train_cache.close()
    val_gen.close()
    val_sp.close()
    val_qs.close()


if __name__ == "__main__":
    main()
