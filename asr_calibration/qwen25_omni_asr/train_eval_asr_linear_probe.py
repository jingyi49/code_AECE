"""Linear Probe ASR baseline (Option A):
Imports AttentionAudioHead verbatim from /path/to/workspace/audio_calibration_final/head_linear_probe.py
and probes the frozen last-layer hidden state h_prompt[-1] [2048] -> Linear(2048, 1) -> sigmoid.
Evaluates ID (GigaSpeech-S 512 + WenetSpeech-S 512) and OOD (asd460 greedy 460).
"""
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, '/path/to/workspace/ASR_prompt_only_code')
from model import asr_edit_stats, compute_binary_metrics, read_rows, write_json

LP_PATH = Path('/path/to/workspace/audio_calibration_final/head_linear_probe.py')
spec = importlib.util.spec_from_file_location('head_linear_probe', str(LP_PATH))
lp_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp_mod)
LinearProbeHead = lp_mod.AttentionAudioHead

CACHE_ROOT = Path('/path/to/workspace/ASR_prompt_only_code/cache_post_audio_eos')
EXP_DIR = Path('/path/to/workspace/audio_calibration_final/asr_exp')
MODEL_PATH = '/path/to/workspace/models/Qwen2.5-Omni-3B'


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_lp_split(split: str) -> list[dict]:
    rows = []
    for task in ('gigaspeech', 'wenetspeech'):
        for r in read_rows(CACHE_ROOT / task / split):
            ph = r['h_prompt'].float()
            if ph.ndim == 3:
                ph = ph[0]
            rows.append({
                'id': r['id'],
                'task': task,
                'h_last': ph[-1].clone(),  # [2048], pre-lm_head hidden state before token 0
                'y0': float(r['y'][0]),
                'lm_logp0': float(r['lm_mean_logp'][0]),
            })
    return rows


@torch.no_grad()
def evaluate_id(head: nn.Module, rows: list[dict], device: str, bs: int = 64) -> dict:
    head.eval()
    by_task = {}
    dummy = torch.empty(0, device=device)
    for task in ('gigaspeech', 'wenetspeech'):
        t_rows = [r for r in rows if r['task'] == task]
        confs, labels = [], []
        for i in range(0, len(t_rows), bs):
            sub = t_rows[i : i + bs]
            tok_h = torch.stack([r['h_last'] for r in sub], dim=0).to(device).unsqueeze(1)  # [B, 1, 2048]
            lg = head(tok_h, dummy, dummy, dummy, dummy, dummy, dummy)
            confs.extend(torch.sigmoid(lg).cpu().tolist())
            labels.extend([int(r['y0']) for r in sub])
        by_task[task] = compute_binary_metrics(labels, confs)
    macro = {
        'auroc': round(float(np.mean([by_task[t]['auroc'] for t in ('gigaspeech', 'wenetspeech')])), 4),
        'accuracy': round(float(np.mean([by_task[t]['accuracy'] for t in ('gigaspeech', 'wenetspeech')])), 4),
        'ece_10_bins': round(float(np.mean([by_task[t]['ece_10_bins'] for t in ('gigaspeech', 'wenetspeech')])), 4),
        'brier': round(float(np.mean([by_task[t]['brier'] for t in ('gigaspeech', 'wenetspeech')])), 4),
    }
    return {'gigaspeech': by_task['gigaspeech'], 'wenetspeech': by_task['wenetspeech'], 'macro': macro}


@torch.no_grad()
def eval_asd460_ood(heads: dict[str, nn.Module], device: str) -> dict:
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    print('Loading Qwen2.5-Omni-3B for asd460 OOD Linear Probe evaluation...', flush=True)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map='cuda:0',
        attn_implementation='sdpa', enable_audio_output=False, local_files_only=True,
    ).eval().requires_grad_(False)
    model.disable_talker()
    thinker = model.thinker
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
    tok = processor.tokenizer
    audio_eos_id = int(tok.convert_tokens_to_ids('<|audio_eos|>'))

    state = {}
    def pre_hook(_m, inputs):
        hidden = inputs[0][:, state['start']:, :]
        state['h'] = hidden.detach()
        return (hidden,)
    thinker.lm_head.register_forward_pre_hook(pre_hook)

    manifest = json.loads(Path('/path/to/workspace/datasets/asd460/asd460.json').read_text(encoding='utf-8'))
    greedy_rows = json.loads(Path('/path/to/workspace/uncertainty2026/results_asd460/asd460/qwen/results.json').read_text(encoding='utf-8'))
    greedy_by_id = {r['id']: r['hyp'] for r in greedy_rows}
    prompt_zh = '请逐字转写这段音频中的中文语音内容，只输出转写文本。'

    dummy = torch.empty(0, device=device)
    scores = {k: [] for k in heads}
    labels = []
    t0 = time.monotonic()

    for i, row in enumerate(manifest, 1):
        wav, _ = librosa.load(row['audio'], sr=16000, mono=True)
        wav = wav.astype(np.float32)
        msg = [{'role': 'user', 'content': [{'type': 'audio', 'audio': row['audio']}, {'type': 'text', 'text': prompt_zh}]}]
        text = processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
        while isinstance(text, list) and len(text) == 1:
            text = text[0]
        inputs = processor(text=[text], audio=[wav], return_tensors='pt', padding=True).to(device).to(torch.bfloat16)
        post_audio_start = int((inputs.input_ids[0] == audio_eos_id).nonzero(as_tuple=True)[0][-1].item()) + 1

        state.clear()
        state['start'] = post_audio_start
        thinker.rope_deltas = None
        _ = thinker(**inputs, use_cache=False, return_dict=True)
        h_last = state['h'][:, -1:, :].float()  # [1, 1, 2048]

        for name, h in heads.items():
            lg = h(h_last, dummy, dummy, dummy, dummy, dummy, dummy)
            scores[name].append(float(torch.sigmoid(lg).item()))
        _, _, gerr = asr_edit_stats(row['text'], greedy_by_id[row['id']], 'wenetspeech')
        labels.append(int(gerr == 0.0))
        if i % 100 == 0 or i == len(manifest):
            print(f'[asd460 LP OOD] {i}/{len(manifest)} ({time.monotonic()-t0:.1f}s)', flush=True)

    return {name: compute_binary_metrics(labels, scores[name]) for name in heads}


def main():
    set_seed(42)
    device = 'cuda'
    train_rows = load_lp_split('train')
    val_rows = load_lp_split('val')
    test_rows = load_lp_split('test')
    print(f'LP loaded train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}', flush=True)

    sel_tr = torch.tensor([r['lm_logp0'] for r in train_rows], dtype=torch.float32)[:, None]
    head = LinearProbeHead(selected_train=sel_tr).to(device)
    print(f'LinearProbeHead trainable params: {sum(p.numel() for p in head.parameters())}', flush=True)

    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-2)
    bce_fn = nn.BCEWithLogitsLoss()
    dummy = torch.empty(0, device=device)

    lp_dir = EXP_DIR / 'runs_linear_probe'
    lp_dir.mkdir(parents=True, exist_ok=True)
    best_auroc = -1.0

    for ep in range(1, 9):
        head.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        tot_loss, steps = 0.0, 0
        for i in range(0, len(order), 8):
            sub = [train_rows[j] for j in order[i : i + 8]]
            tok_h = torch.stack([r['h_last'] for r in sub], dim=0).to(device).unsqueeze(1)
            y = torch.tensor([r['y0'] for r in sub], dtype=torch.float32, device=device)
            lg = head(tok_h, dummy, dummy, dummy, dummy, dummy, dummy)
            loss = bce_fn(lg, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        val_m = evaluate_id(head, val_rows, device)
        mac = val_m['macro']
        print(f"[LP ep {ep}/8] loss={tot_loss/steps:.4f} | val_macro AUROC={mac['auroc']:.4f} Acc={mac['accuracy']*100:.2f}% ECE={mac['ece_10_bins']:.4f} Brier={mac['brier']:.4f}", flush=True)
        torch.save({'state_dict': head.state_dict(), 'epoch': ep, 'val': val_m}, lp_dir / 'last.pt')
        if mac['auroc'] > best_auroc:
            best_auroc = mac['auroc']
            torch.save({'state_dict': head.state_dict(), 'epoch': ep, 'val': val_m}, lp_dir / 'best.pt')

    h_best = LinearProbeHead(selected_train=sel_tr).to(device)
    h_best.load_state_dict(torch.load(lp_dir / 'best.pt', map_location=device, weights_only=False)['state_dict'])
    h_last = LinearProbeHead(selected_train=sel_tr).to(device)
    h_last.load_state_dict(torch.load(lp_dir / 'last.pt', map_location=device, weights_only=False)['state_dict'])

    id_best = evaluate_id(h_best, test_rows, device)
    id_last = evaluate_id(h_last, test_rows, device)
    asd_ood = eval_asd460_ood({'lp_best': h_best, 'lp_last': h_last}, device)

    res = {'id_test_best': id_best, 'id_test_last': id_last, 'asd460_ood_greedy': asd_ood}
    write_json(EXP_DIR / 'linear_probe_results.json', res)
    print('ASR_LINEAR_PROBE_DONE', json.dumps(res, indent=2), flush=True)


if __name__ == '__main__':
    main()
