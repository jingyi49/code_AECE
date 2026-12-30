"""FTP + Temperature Scaling baseline fitted on all 126,793 3-domain training samples.

Exact formulation:
  Given full-vocabulary First-Token Probability p = FTP in (0, 1),
  z = logit(p) = log(p / (1 - p)),
  p_TS = sigmoid(z / T),
  where T > 0 is fitted by minimizing NLL (BCEWithLogitsLoss) via L-BFGS on all 126,793 train samples:
    - Natural unweighted (all 126,793): T = 1.5338
    - 3-domain balanced (30:35:35):     T = 1.6820
"""
import io
import json
import math
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch

EXP = Path("/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp")
QSE = EXP / "qs_full_exp"
SPE = EXP / "mmsu_speech_exp"


def prob_to_logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def fit_temperature_scaling(z_tr: torch.Tensor, y_tr: torch.Tensor, weights: torch.Tensor | None = None) -> float:
    """Fit single scalar temperature T > 0 minimizing (weighted) BCE on logit(FTP) / T."""
    if weights is None:
        weights = torch.full((len(z_tr),), 1.0 / len(z_tr), dtype=torch.float64)
    log_T = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.5, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = (
            weights
            * torch.nn.functional.binary_cross_entropy_with_logits(
                z_tr / torch.exp(log_T), y_tr, reduction="none"
            )
        ).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_T).item())


def apply_temperature_scaling(ftp_probs: list[float], T: float) -> list[float]:
    return [1.0 / (1.0 + math.exp(-prob_to_logit(p) / T)) for p in ftp_probs]


def eval_probs(y: list[int], pr: list[float]) -> dict:
    n = len(y)
    acc = sum((1 if x >= 0.5 else 0) == yi for x, yi in zip(pr, y)) / n
    npos, nneg = sum(y), n - sum(y)
    pairs = sorted(zip(pr, y), key=lambda x: x[0])
    rs, s = 0.0, 0
    while s < n:
        e = s + 1
        while e < n and pairs[e][0] == pairs[s][0]:
            e += 1
        rs += ((s + 1 + e) / 2.0) * sum(pairs[k][1] for k in range(s, e))
        s = e
    auc = (rs - npos * (npos + 1) / 2.0) / (npos * nneg)
    ece = 0.0
    for i in range(10):
        lo, hi = i / 10.0, (i + 1) / 10.0
        idx = [k for k, x in enumerate(pr) if x >= lo and (x < hi if i < 9 else x <= hi)]
        if idx:
            ece += (len(idx) / n) * abs(sum(pr[k] for k in idx) / len(idx) - sum(y[k] for k in idx) / len(idx))
    brier = sum((x - yi) ** 2 for x, yi in zip(pr, y)) / n
    return dict(acc=acc, ece=ece, brier=brier, auc=auc)


def scan_shard(args):
    db_path, domain, allow = args
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.execute("PRAGMA query_only=ON")
    out = []
    for rid, payload in con.execute("SELECT id, payload FROM samples"):
        if allow is not None and rid not in allow:
            continue
        row = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
        ftp = min(max(math.exp(float(row["prediction_b"][0, 2048].item())), 1e-6), 1.0 - 1e-6)
        out.append((ftp, float(row["correct"]), domain))
    con.close()
    return out


def main():
    t0 = time.monotonic()
    gen_allow = {l.strip() for l in (EXP / "val3k_exp/train35k.allowlist.txt").read_text().splitlines() if l.strip()}
    jobs = [(EXP / "cache/features-00000-of-00001.sqlite", "general", gen_allow)]
    for p in sorted((SPE / "sp_train_cache").glob("features-*.sqlite")):
        jobs.append((p, "speech", None))
    for p in sorted((QSE / "qs_train_cache").glob("features-*.sqlite")):
        jobs.append((p, "qualispeech", None))

    all_samples = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for chunk in ex.map(scan_shard, jobs):
            all_samples.extend(chunk)

    p_tr = torch.tensor([x[0] for x in all_samples], dtype=torch.float64)
    y_tr = torch.tensor([x[1] for x in all_samples], dtype=torch.float64)
    z_tr = torch.log(p_tr / (1.0 - p_tr))

    T_uni = fit_temperature_scaling(z_tr, y_tr, weights=None)
    print(f"FITTED on {len(all_samples)} samples ({time.monotonic()-t0:.1f}s): T={T_uni:.4f}", flush=True)

    root = SPE / "official_eval_3dom"
    for dname, paths in [
        ("MMAU", [root / "res_mmau_1000/predictions.jsonl"]),
        ("MMSU", [root / "res_mmsu_5000/predictions.jsonl"]),
        ("QualiSpeech", [root / "res_qs_test_p0/predictions.jsonl", root / "res_qs_test_p1/predictions.jsonl"]),
    ]:
        rows = [json.loads(l) for p in paths for l in p.open() if l.strip()]
        y = [int(r["correct"]) for r in rows]
        p_ts = apply_temperature_scaling([float(r["ftp_p"]) for r in rows], T_uni)
        m = eval_probs(y, p_ts)
        print(f"{dname:11s} | Acc@0.5={m['acc']*100:5.2f}% | ECE_10={m['ece']:.4f} | Brier={m['brier']:.4f} | AUROC={m['auc']:.4f}")


if __name__ == "__main__":
    main()
