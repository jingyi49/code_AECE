"""FTP + Temperature Scaling baseline for ASR.
Exact formulation from user's MCQ Temperature Scaling script:
  Given full-vocabulary First-Token Probability p = FTP in (0, 1),
  z = logit(p) = log(p / (1 - p)),
  p_TS = sigmoid(z / T),
  where T > 0 is fitted by minimizing NLL (BCEWithLogitsLoss) via L-BFGS on all 4,096 ASR train samples.
Also evaluates uncalibrated FTP (T=1.0) on ID (GigaSpeech-S 512 + WenetSpeech-S 512) and OOD (asd460 greedy 460).
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, '/path/to/workspace/ASR_prompt_only_code')
from model import asr_edit_stats, compute_binary_metrics, read_rows, write_json

CACHE_ROOT = Path('/path/to/workspace/ASR_prompt_only_code/cache_post_audio_eos')
EXP_DIR = Path('/path/to/workspace/audio_calibration_final/asr_exp')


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
                z_tr / torch.exp(log_T), y_tr, reduction='none'
            )
        ).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_T).item())


def apply_temperature_scaling(ftp_probs: list[float], T: float) -> list[float]:
    return [1.0 / (1.0 + math.exp(-prob_to_logit(p) / T)) for p in ftp_probs]


def load_ftp_split(split: str) -> dict[str, tuple[list[float], list[float], list[int]]]:
    out = {}
    for task in ('gigaspeech', 'wenetspeech'):
        ftps, mtps, ys = [], [], []
        for r in read_rows(CACHE_ROOT / task / split):
            # b[0][0, 1] is lp.topk(4, dim=-1).values[0] = max_v log P(y_0 = v | x) = log(FTP)
            ftps.append(float(math.exp(float(r['b'][0][0, 1]))))
            mtps.append(float(math.exp(float(r['lm_mean_logp'][0]))))
            ys.append(int(r['y'][0]))
        out[task] = (ftps, mtps, ys)
    return out


def eval_id(data: dict, T_ftp: float, T_mtp: float) -> dict:
    res = {'ftp_raw': {}, 'ftp_ts': {}, 'mean_tok_prob_ts': {}}
    for task in ('gigaspeech', 'wenetspeech'):
        ftps, mtps, ys = data[task]
        res['ftp_raw'][task] = compute_binary_metrics(ys, ftps)
        res['ftp_ts'][task] = compute_binary_metrics(ys, apply_temperature_scaling(ftps, T_ftp))
        res['mean_tok_prob_ts'][task] = compute_binary_metrics(ys, apply_temperature_scaling(mtps, T_mtp))
    for method in res:
        res[method]['macro'] = {
            k: round(float(np.mean([res[method][t][k] for t in ('gigaspeech', 'wenetspeech')])), 4)
            for k in ('auroc', 'accuracy', 'ece_10_bins', 'brier')
        }
    return res


def eval_asd460(T_ftp: float, T_mtp: float) -> dict:
    manifest = json.loads(Path('/path/to/workspace/datasets/asd460/asd460.json').read_text(encoding='utf-8'))
    greedy_rows = json.loads(Path('/path/to/workspace/uncertainty2026/results_asd460/asd460/qwen/results.json').read_text(encoding='utf-8'))
    by_id = {r['id']: r for r in greedy_rows}
    ftps, mtps, ys = [], [], []
    for row in manifest:
        gr = by_id[row['id']]
        _, _, gerr = asr_edit_stats(row['text'], gr['hyp'], 'wenetspeech')
        ys.append(int(gerr == 0.0))
        ftps.append(float(gr['scores']['TOP1']))
        mtps.append(float(math.exp(-float(gr['scores']['LNE']))))
    return {
        'ftp_raw': compute_binary_metrics(ys, ftps),
        'ftp_ts': compute_binary_metrics(ys, apply_temperature_scaling(ftps, T_ftp)),
        'mean_tok_prob_ts': compute_binary_metrics(ys, apply_temperature_scaling(mtps, T_mtp)),
    }


def main():
    tr = load_ftp_split('train')
    te = load_ftp_split('test')

    tr_ftps = tr['gigaspeech'][0] + tr['wenetspeech'][0]
    tr_mtps = tr['gigaspeech'][1] + tr['wenetspeech'][1]
    tr_ys = tr['gigaspeech'][2] + tr['wenetspeech'][2]

    z_ftp = torch.tensor([prob_to_logit(p) for p in tr_ftps], dtype=torch.float64)
    z_mtp = torch.tensor([prob_to_logit(p) for p in tr_mtps], dtype=torch.float64)
    y_t = torch.tensor(tr_ys, dtype=torch.float64)

    T_ftp = fit_temperature_scaling(z_ftp, y_t)
    T_mtp = fit_temperature_scaling(z_mtp, y_t)
    print(f'Fitted T_ftp={T_ftp:.4f} (n={len(tr_ys)}), T_mean_tok_prob={T_mtp:.4f}', flush=True)

    id_res = eval_id(te, T_ftp, T_mtp)
    asd_res = eval_asd460(T_ftp, T_mtp)
    out = {
        'n_train': len(tr_ys),
        'T_ftp': round(T_ftp, 6),
        'T_mean_tok_prob': round(T_mtp, 6),
        'id_test': id_res,
        'asd460_ood_greedy': asd_res,
    }
    write_json(EXP_DIR / 'ftp_ts_results.json', out)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main()
