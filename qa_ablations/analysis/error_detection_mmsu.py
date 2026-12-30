"""Selective error detection (review budget sweep & AURC) on MMSU-Perception (n=2,580)."""
import numpy as np

def aurc(y_correct, scores):
    order = np.argsort(-scores, kind="mergesort")
    errs = 1 - y_correct[order]
    risks = np.cumsum(errs) / np.arange(1, len(y_correct) + 1)
    return float(np.mean(risks))

def review_budget_metrics(y_correct, scores, frac):
    n = len(y_correct)
    k = int(round(n * frac))
    is_err = 1 - y_correct
    n_err = int(is_err.sum())
    order = np.argsort(scores, kind="mergesort")
    caught = int(is_err[order[:k]].sum())
    return {
        "budget": frac,
        "reviewed": k,
        "caught_errors": caught,
        "total_errors": n_err,
        "precision": caught / k,
        "error_recall": caught / n_err,
        "selective_acc": float(y_correct[order[k:]].mean()),
    }

if __name__ == "__main__":
    print("Import aurc() and review_budget_metrics() for selective prediction evaluation.")
