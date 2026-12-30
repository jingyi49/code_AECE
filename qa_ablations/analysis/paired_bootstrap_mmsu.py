"""Paired bootstrap 95% CI and Difference-in-Gains (Perception vs. Reasoning) on MMSU (n=4,996)."""
import argparse, json, os
import numpy as np
from sklearn.metrics import roc_auc_score

BAD4_REASONING = {
    "mmsu_stress_based_reasoning_ad6bdb44-58c4-43bf-bad3-a63d7d17028a",
    "mmsu_stress_based_reasoning_b81cd3d3-00c4-47c4-a946-e30aec355015",
    "mmsu_stress_based_reasoning_b64d5976-8dcd-4f7d-8411-9bbe90a51667",
    "mmsu_dialogue_reasoning_1855b758-b438-43e4-8581-6d53580c4c7b",
}

def softgate(p1, p2, alpha, beta):
    p1 = np.clip(p1, 1e-7, 1.0 - 1e-7)
    p2 = np.clip(p2, 1e-7, 1.0 - 1e-7)
    z1 = np.log(p1 / (1.0 - p1))
    z2 = np.log(p2 / (1.0 - p2))
    g = 1.0 / (1.0 + np.exp(-np.clip(alpha * z1 + beta, -40.0, 40.0)))
    return 1.0 / (1.0 + np.exp(-np.clip((1.0 - g) * z1 + g * z2, -40.0, 40.0)))

def paired_bootstrap(y, p_full, p_hle, B=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        diffs[b] = roc_auc_score(y[idx], p_full[idx]) - roc_auc_score(y[idx], p_hle[idx])
    obs = roc_auc_score(y, p_full) - roc_auc_score(y, p_hle)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    pval = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))
    return {"obs_d_auroc": float(obs), "ci_95": [float(lo), float(hi)], "p_value": pval, "samples": diffs}

if __name__ == "__main__":
    print("Import paired_bootstrap() or softgate() with your MMSU predictions.jsonl files.")
