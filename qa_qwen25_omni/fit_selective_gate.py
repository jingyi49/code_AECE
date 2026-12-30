"""Selective Stage-2 Calibration Gate (Zero Test Leakage):
1. Runs Stage-1 (s1_m30_35_35/last.pt) and Stage-2 (s2_noce_bcebrier/best.pt & s2_noce_bce/best.pt)
   on the 3-domain held-out validation set (val_general 3,000 + val_speech 1,500 + val_qs 3,500).
2. Fits lightweight domain-agnostic gates strictly on validation (1/3 : 1/3 : 1/3 domain weights):
   - Soft Gate (2 params):  g(x) = sigmoid(alpha * z1 + beta),   z_hat = (1 - g) * z1 + g * z2
   - Hard Gate (1 param):   g(x) = 1[p1 >= tau],                 z_hat = z2 if p1 >= tau else z1
   - Rich Gate (4 params):  g(x) = sigmoid(w1*z1 + w2*ftp_z + w3*(z2-z1) + b)
3. Evaluates zero-shot on official MMAU (1,000), MMSU (5,000), QualiSpeech-test (12,964).
"""
import json
import math
import sys
from pathlib import Path
import torch

EXP = Path("/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp")
QSE = EXP / "qs_full_exp"
SPE = EXP / "mmsu_speech_exp"
sys.path.insert(0, str(EXP / "val3k_exp"))
sys.path.insert(0, str(QSE))
import train_abcd_val3k as base
from train_qs_full import FastShardCache


@torch.inference_mode()
def collect_val_logits(model, cache: FastShardCache, device: str):
    model.eval()
    requests = [(cache.ids[i:i + 32], None) for i in range(0, len(cache.ids), 32)]
    out = {}
    for ids, _state, rows in base.read_batches(cache, requests, workers=2):
        logits = model(*base.make_multi_batch(
            [r["prediction_b"] for r in rows],
            [r["e"] for r in rows],
            [r["prompt_h"] for r in rows],
            [r.get("prediction_index") for r in rows],
            device,
        )).detach().cpu().tolist()
        for r, z in zip(rows, logits):
            ftp = min(max(math.exp(float(r["prediction_b"][0, 2048].item())), 1e-6), 1.0 - 1e-6)
            out[r["id"]] = (float(z), float(r["correct"]), ftp)
    return out


def eval_metrics(y, pr):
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


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    val_gen = FastShardCache(EXP / "cache", EXP / "open38k.train.jsonl", id_allowlist=EXP / "val3k_exp/val3k.allowlist.txt")
    val_sp = FastShardCache(SPE / "sp_val_cache", SPE / "mmsu_speech_val_1500.manifest.jsonl")
    val_qs = FastShardCache(QSE / "qs_val_cache", QSE / "qs_val_15169.manifest.jsonl", id_allowlist=QSE / "qs_val_3500.allowlist.txt")

    m_s1 = base.load_head(EXP / "head_abcd_letter_ctx.py", device, SPE / "s1_m30_35_35/last.pt")
    m_s2 = base.load_head(EXP / "head_abcd_letter_ctx.py", device, None)
    m_s2.load_state_dict(torch.load(SPE / "s2_noce_bcebrier/best.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    m_s2.to(device).eval()

    val_data = []  # (z1, z2, y, ftp_z, domain)
    for dname, fc in [("general", val_gen), ("speech", val_sp), ("qualispeech", val_qs)]:
        d1 = collect_val_logits(m_s1, fc, device)
        d2 = collect_val_logits(m_s2, fc, device)
        for rid in fc.ids:
            z1, y, ftp = d1[rid]
            z2, _, _ = d2[rid]
            ftp_z = math.log(ftp / (1.0 - ftp))
            val_data.append((z1, z2, y, ftp_z, dname))
        print(f"VAL_COLLECTED {dname}: n={len(fc.ids)}", flush=True)
    val_gen.close(); val_sp.close(); val_qs.close()

    z1_v = torch.tensor([x[0] for x in val_data], dtype=torch.float64)
    z2_v = torch.tensor([x[1] for x in val_data], dtype=torch.float64)
    y_v = torch.tensor([x[2] for x in val_data], dtype=torch.float64)
    fz_v = torch.tensor([x[3] for x in val_data], dtype=torch.float64)
    dom_counts = {d: sum(1 for x in val_data if x[4] == d) for d in ("general", "speech", "qualispeech")}
    w_v = torch.tensor([1.0 / (3.0 * dom_counts[x[4]]) for x in val_data], dtype=torch.float64)

    # 1. Fit 2-param Soft Gate: g = sigmoid(alpha * z1 + beta)
    alpha = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    beta = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([alpha, beta], lr=0.5, max_iter=200)
    def closure_soft():
        opt.zero_grad()
        g = torch.sigmoid(alpha * z1_v + beta)
        zh = (1.0 - g) * z1_v + g * z2_v
        bce = torch.nn.functional.binary_cross_entropy_with_logits(zh, y_v, reduction="none")
        brier = (torch.sigmoid(zh) - y_v) ** 2
        loss = (w_v * (bce + 0.5 * brier)).sum()
        loss.backward()
        return loss
    opt.step(closure_soft)
    a_s, b_s = float(alpha.item()), float(beta.item())
    print(f"FITTED_SOFT_GATE: alpha={a_s:.4f}, beta={b_s:.4f}", flush=True)

    # 2. Fit 1-param Hard Gate on val: p1 >= tau -> use S2, else S1
    p1_v = torch.sigmoid(z1_v)
    best_tau, best_loss = 0.5, 1e9
    for t_int in range(5, 96, 5):
        tau = t_int / 100.0
        zh = torch.where(p1_v >= tau, z2_v, z1_v)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(zh, y_v, reduction="none")
        brier = (torch.sigmoid(zh) - y_v) ** 2
        lv = float((w_v * (bce + 0.5 * brier)).sum().item())
        if lv < best_loss:
            best_loss, best_tau = lv, tau
    print(f"FITTED_HARD_GATE: tau={best_tau:.2f} (val_loss={best_loss:.5f})", flush=True)

    # 3. Fit 4-param Rich Gate: g = sigmoid(w1*z1 + w2*fz + w3*(z2-z1) + b)
    wr = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt_r = torch.optim.LBFGS([wr], lr=0.5, max_iter=200)
    def closure_rich():
        opt_r.zero_grad()
        g = torch.sigmoid(wr[0] * z1_v + wr[1] * fz_v + wr[2] * (z2_v - z1_v) + wr[3])
        zh = (1.0 - g) * z1_v + g * z2_v
        bce = torch.nn.functional.binary_cross_entropy_with_logits(zh, y_v, reduction="none")
        brier = (torch.sigmoid(zh) - y_v) ** 2
        loss = (w_v * (bce + 0.5 * brier)).sum() + 1e-3 * (wr[:3] ** 2).sum()
        loss.backward()
        return loss
    opt_r.step(closure_rich)
    wr_vals = [float(x) for x in wr.detach().tolist()]
    print(f"FITTED_RICH_GATE: w={wr_vals}", flush=True)

    # Zero-shot evaluation on official MMAU (1,000), MMSU (5,000), QualiSpeech-test (12,964)
    def load_map(paths, conf_key):
        mp = {}
        for p in paths:
            with p.open(encoding="utf-8") as f:
                for l in f:
                    if l.strip():
                        r = json.loads(l)
                        mp[r["id"]] = (float(r[conf_key]), int(r["correct"]), float(r["ftp_p"]))
        return mp

    def prob_to_logit(p):
        p = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(p / (1.0 - p))

    R1 = SPE / "official_eval_3dom"
    R2 = SPE / "official_eval_s2_noce"
    ds_defs = [
        ("MMAU", ["res_mmau_1000/predictions.jsonl"]),
        ("MMSU", ["res_mmsu_5000/predictions.jsonl"]),
        ("QualiSpeech", ["res_qs_test_p0/predictions.jsonl", "res_qs_test_p1/predictions.jsonl"]),
    ]
    agg = {k: [] for k in ("Stage1", "Stage2_BB", "SoftGate_2p", "HardGate_1p", "RichGate_4p")}
    for dname, rels in ds_defs:
        m1 = load_map([R1 / r for r in rels], "m30_35_35_last_conf")
        m2 = load_map([R2 / r for r in rels], "s2_bb_best_conf")
        ids = sorted(m1.keys())
        y = [m1[i][1] for i in ids]
        p1 = [m1[i][0] for i in ids]
        p2 = [m2[i][0] for i in ids]
        z1 = [prob_to_logit(x) for x in p1]
        z2 = [prob_to_logit(x) for x in p2]
        fz = [prob_to_logit(m1[i][2]) for i in ids]

        p_soft, p_hard, p_rich, g_soft_list = [], [], [], []
        for x1, x2, pp1, fzi in zip(z1, z2, p1, fz):
            gs = 1.0 / (1.0 + math.exp(-(a_s * x1 + b_s)))
            g_soft_list.append(gs)
            p_soft.append(1.0 / (1.0 + math.exp(-((1.0 - gs) * x1 + gs * x2))))
            p_hard.append(1.0 / (1.0 + math.exp(-(x2 if pp1 >= best_tau else x1))))
            gr = 1.0 / (1.0 + math.exp(-(wr_vals[0] * x1 + wr_vals[1] * fzi + wr_vals[2] * (x2 - x1) + wr_vals[3])))
            p_rich.append(1.0 / (1.0 + math.exp(-((1.0 - gr) * x1 + gr * x2))))

        print(f"=== {dname} (n={len(ids)}, mean_g_soft={sum(g_soft_list)/len(g_soft_list):.3f}) ===")
        for name, pr in [("Stage1", p1), ("Stage2_BB", p2), ("SoftGate_2p", p_soft), ("HardGate_1p", p_hard), ("RichGate_4p", p_rich)]:
            m = eval_metrics(y, pr)
            agg[name].append(m)
            print(f"{name:12s} | Acc@0.5={m['acc']*100:5.2f}% | ECE_10={m['ece']:.4f} | Brier={m['brier']:.4f} | AUROC={m['auc']:.4f}")

    print("=== 3-BENCH MACRO AVG ===")
    for name, ms in agg.items():
        print(f"{name:12s} | Acc@0.5={sum(x['acc'] for x in ms)/3*100:5.2f}% | ECE_10={sum(x['ece'] for x in ms)/3:.4f} | Brier={sum(x['brier'] for x in ms)/3:.4f} | AUROC={sum(x['auc'] for x in ms)/3:.4f}")

    (SPE / "selective_gate_params.json").write_text(json.dumps({
        "soft_gate": {"alpha": a_s, "beta": b_s},
        "hard_gate": {"tau": best_tau},
        "rich_gate": {"weights": wr_vals},
    }, indent=2))


if __name__ == "__main__":
    main()
