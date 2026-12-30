"""Fast, bit-exact Candidate Log-Likelihood Reranking & Confidence-Head Reranking
for Qwen2.5-Omni-3B on MMAU (1,000), MMSU (4,945), and QualiSpeech (12,964).
"""
import argparse
import csv
import io
import json
import math
import re
import sys
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

sys.path.insert(0, '/path/to/workspace/audio_calibration_final')
from head_abcd_letter_ctx import AttentionAudioHead, HIDDEN_DIM

LETTERS = 'ABCDEFGH'
MODEL_PATH = '/path/to/workspace/models/Qwen2.5-Omni-3B'
CKPT_DIR = Path('/path/to/workspace/audio_calibration_final/checkpoints')
OUT_DIR = Path('/path/to/workspace/audio_calibration_final/qa_rerank_exp')

QS_ASPECTS = [
    ('Speed', 'speed', 'Speed', 'How would you assess the speaking speed in the audio?',
     ['5. Very fast', '4. Mostly fast', '3. Moderate speed', '2. Fairly slow', '1. Very slow']),
    ('Naturalness', 'naturalness', 'Naturalness', 'How would you rate the naturalness of the audio?',
     ['5. Very natural', '4. Mostly natural', '3. Somewhat natural', '2. Fairly unnatural', '1. Very unnatural']),
    ('Background noise', 'noise', 'Noise', 'How would you rate the noise level in the audio?',
     ['5. Not noticeable', '4. Slightly noticeable', '3. Noticeable but not intrusive', '2. Somewhat intrusive', '1. Very intrusive']),
    ('Distortion', 'distortion', 'Distortion', 'How would you rate the level of distortion in the audio?',
     ['5. Not distorted', '4. Slightly distorted', '3. Somewhat distorted', '2. Fairly distorted', '1. Very distorted']),
    ('Listening effort', 'listening_effort', 'Listening effort', 'How would you rate the intelligibility of the audio you just listened to?',
     ['5. Complete relaxation possible; no effort required', '4. Attention necessary; no appreciable effort required',
      '3. Moderate effort required', '2. Considerable effort required', '1. No meaning understood with any feasible effort']),
    ('Continuity', 'continuity', 'Continuity', 'How would you rate the continuity of the audio?',
     ['5. Very smooth', '4. Mostly smooth', '3. Somewhat smooth', '2. Fairly disjointed', '1. Very disjointed']),
    ('Overall quality', 'overall', 'Overall', 'How would you rate the overall quality of the audio?',
     ['5. excellent', '4. good', '3. fair', '2. poor', '1. bad']),
]


def norm_text(text: str) -> str:
    cleaned = unicodedata.normalize('NFKC', str(text)).casefold().replace('_', ' ').strip()
    return ' '.join(cleaned.strip('"\'').rstrip('.!?。！？').split())


def strip_choice_prefix(s: str) -> str:
    return re.sub(r'^\s*\(?[A-Ha-h]\)?[\.\)\:]\s*', '', str(s)).strip()


def abcd_prompt(question: str, choices: list[str]) -> str:
    lines = [f'{LETTERS[i]}. {c}' for i, c in enumerate(choices)]
    return (
        'Answer the following multiple-choice question based on the audio.\n\n'
        f'Question: {question}\n\n'
        + '\n'.join(lines) + '\n\n'
        'Please respond with only the letter of the correct answer.'
    )


def load_wav_16k(src) -> np.ndarray:
    if isinstance(src, bytes):
        data, sr = sf.read(io.BytesIO(src), dtype='float32', always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
        if sr != 16000:
            data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        return data.astype(np.float32)
    wav, _ = librosa.load(str(src), sr=16000, mono=True)
    return wav.astype(np.float32)


def load_mmau():
    t = pq.read_table('/path/to/workspace/datasets/MMAU-test-mini/test_mini.parquet')
    rows = []
    for i in range(t.num_rows):
        raw_choices = [str(c) for c in t['choices'][i].as_py()]
        choices = [strip_choice_prefix(c) for c in raw_choices]
        ans = str(t['answer'][i].as_py())
        ans_clean = strip_choice_prefix(ans)
        gold_idx = None
        for j, (rc, cc) in enumerate(zip(raw_choices, choices)):
            if ans == rc or norm_text(ans_clean) == norm_text(cc):
                gold_idx = j
                break
        if gold_idx is None:
            m = re.match(r'^\s*\(?([A-H])\)?', ans, re.I)
            if m:
                gold_idx = LETTERS.index(m.group(1).upper())
        ctx = t['context'][i].as_py()
        rows.append({
            'id': f'mmau_{i:04d}',
            'question': str(t['instruction'][i].as_py()),
            'choices': choices,
            'gold_index': int(gold_idx),
            'audio_src': ctx['bytes'],
        })
    return rows


def load_mmsu():
    root = Path('/path/to/workspace/datasets/MMSU')
    meta = json.loads((root / 'mmsu-meta.json').read_text(encoding='utf-8'))
    rows = []
    for r in meta:
        choices = []
        for k in ('choice_a', 'choice_b', 'choice_c', 'choice_d', 'choice_e'):
            v = r.get(k)
            if v is not None and str(v).strip() != '':
                choices.append(str(v).strip())
        gt = str(r['answer_gt']).strip()
        gold_idx = None
        for j, c in enumerate(choices):
            if norm_text(gt) == norm_text(c):
                gold_idx = j
                break
        if gold_idx is None:
            continue
        ap = root / str(r['audio_path']).lstrip('/')
        if not ap.exists():
            continue
        rows.append({
            'id': str(r['id']),
            'question': str(r['question']),
            'choices': choices,
            'gold_index': int(gold_idx),
            'audio_src': str(ap),
        })
    return rows


def load_qualispeech():
    root = Path('/path/to/workspace/datasets/QualiSpeech')
    wav_dir = root / 'data' / 'test_wavs' / 'test'
    rows = []
    with (root / 'test.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            wav_name = r['id'].strip()
            wp = wav_dir / wav_name
            if not wp.exists():
                continue
            for col, slug, cat, question, choices in QS_ASPECTS:
                raw_score = r[col].strip()
                try:
                    score = int(round(float(raw_score)))
                except Exception:
                    continue
                if score < 1 or score > 5:
                    continue
                gold_idx = 5 - score
                rows.append({
                    'id': f'qs_test_{slug}_{wav_name}',
                    'question': question,
                    'choices': choices,
                    'gold_index': gold_idx,
                    'audio_src': str(wp),
                })
    return rows


def compute_auroc(scores, labels):
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(scores, dtype=np.float64)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        return float('nan')
    order = np.argsort(p, kind='mergesort')
    sp, sy = p[order], y[order]
    ranks = np.empty(len(sp), dtype=np.float64)
    i = 0
    while i < len(sp):
        j = i + 1
        while j < len(sp) and sp[j] == sp[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[sy == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def compute_cal_metrics(y_list, p_list):
    y = np.asarray(y_list, dtype=np.float64)
    p = np.asarray(p_list, dtype=np.float64)
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        m = (p >= lo) & (p <= hi if b == 9 else p < hi)
        if m.any():
            ece += float(m.mean()) * abs(float(p[m].mean()) - float(y[m].mean()))
    return {
        'auroc': round(compute_auroc(p, y), 4),
        'acc05': round(float(((p >= 0.5).astype(np.float64) == y).mean()), 4),
        'ece': round(float(ece), 4),
        'brier': round(float(((p - y) ** 2).mean()), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', nargs='+', default=['mmau', 'mmsu', 'qualispeech'])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = 'cuda:0'

    # Load heads
    heads = {}
    for name, fname in [('s1', 's1_m30_35_35_last.pt'), ('s2', 's2_noce_bcebrier_best.pt')]:
        h = AttentionAudioHead().to(device)
        sd = torch.load(CKPT_DIR / fname, map_location=device, weights_only=False)['state_dict']
        h.load_state_dict(sd, strict=True)
        h.eval()
        heads[name] = h
        print(f'Loaded head {name} <- {fname}', flush=True)

    # Load Qwen2.5-Omni-3B
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map=device,
        attn_implementation='sdpa', enable_audio_output=False, local_files_only=True,
    ).eval().requires_grad_(False)
    model.disable_talker()
    thinker = model.thinker
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
    tok = processor.tokenizer

    eos_cfg = thinker.generation_config.eos_token_id
    primary_eos = eos_cfg if isinstance(eos_cfg, int) else eos_cfg[0]
    audio_token_id = getattr(thinker.config, 'audio_token_index', None) or tok.convert_tokens_to_ids('<|AUDIO|>')
    audio_eos_id = tok.convert_tokens_to_ids('<|audio_eos|>')
    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]

    state = {}
    def _pre_lm_head(_m, ins):
        if state.get('cap_h', False):
            state['prompt_h_all'] = ins[0][0].detach()
            return (ins[0][:, -1:, :],)
        return (ins[0][:, -1:, :],)

    orig_audio = thinker.get_audio_features
    def _cap_audio(*a, **kw):
        if state.get('cap_a', False):
            if 'audio' not in state:
                state['audio'] = orig_audio(*a, **kw).detach()
            return state['audio']
        return orig_audio(*a, **kw)

    thinker.lm_head.register_forward_pre_hook(_pre_lm_head)
    thinker.get_audio_features = _cap_audio

    loaders = {'mmau': load_mmau, 'mmsu': load_mmsu, 'qualispeech': load_qualispeech}
    all_summary = {}

    for bench in args.bench:
        t0 = time.monotonic()
        rows = loaders[bench]()
        print(f'\n=== [{bench}] Loaded {len(rows)} questions ===', flush=True)

        wav_cache = {}  # speeds up QualiSpeech (7 aspects share same wav)
        n = 0
        c_greedy = 0
        c_ll1 = 0
        c_ll2 = 0
        c_head = {hn: 0 for hn in heads}
        y_greedy = []
        p_ftp = []
        p_head = {hn: [] for hn in heads}

        with torch.inference_mode():
            for idx, r in enumerate(rows, 1):
                src = r['audio_src']
                if isinstance(src, str):
                    if src not in wav_cache:
                        if len(wav_cache) > 4:
                            wav_cache.clear()
                        wav_cache[src] = load_wav_16k(src)
                    wav = wav_cache[src]
                else:
                    wav = load_wav_16k(src)

                K = len(r['choices'])
                prompt_str = abcd_prompt(r['question'], r['choices'])
                msg = [{'role': 'user', 'content': [{'type': 'audio', 'audio': 'placeholder.wav'}, {'type': 'text', 'text': prompt_str}]}]
                text = processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
                while isinstance(text, list) and len(text) == 1:
                    text = text[0]
                raw_in = processor(text=[text], audio=[wav], return_tensors='pt', padding=True, use_audio_in_video=False).to(device)
                inputs = {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in raw_in.items()}

                # Pass 1: prompt forward with KV cache
                state.clear()
                state['cap_h'] = True
                state['cap_a'] = True
                thinker.rope_deltas = None
                out0 = thinker(**inputs, use_cache=True, return_dict=True)
                state['cap_h'] = False
                state['cap_a'] = False

                lp0 = out0.logits[0, -1].float().log_softmax(-1)
                top1_tid = int(lp0.argmax().item())
                top1_p = float(math.exp(float(lp0[top1_tid].item())))
                cand_lids = letter_ids[:K]
                lp_first = torch.tensor([float(lp0[tid].item()) for tid in cand_lids], device=device)

                # Greedy letter match
                pred_idx = cand_lids.index(top1_tid) if top1_tid in cand_lids else None
                if pred_idx is None:
                    # fallback: decode top1 token text
                    txt0 = tok.decode([top1_tid], skip_special_tokens=True).strip().upper()
                    if len(txt0) >= 1 and txt0[0] in LETTERS[:K]:
                        pred_idx = LETTERS[:K].index(txt0[0])

                # Extract prompt_h and audio_e
                ids_list = inputs['input_ids'][0].tolist()
                start_idx = 0
                for pos in range(len(ids_list) - 1, -1, -1):
                    if ids_list[pos] == audio_token_id:
                        start_idx = pos + 1
                        if start_idx < len(ids_list) and ids_list[start_idx] == audio_eos_id:
                            start_idx += 1
                        break
                prompt_h = state['prompt_h_all'][start_idx:].float()
                audio_e = state['audio'].float()
                if audio_e.ndim == 3:
                    audio_e = audio_e[0]

                # Pass 2: batched 1-token KV-cached step for P(eos | prompt, letter_c)
                pkv = out0.past_key_values
                pkv.batch_repeat_interleave(K)
                prompt_len = inputs['input_ids'].shape[1]
                if thinker.rope_deltas is not None:
                    thinker.rope_deltas = thinker.rope_deltas.expand(K, -1)
                cand_ids_t = torch.tensor(cand_lids, dtype=torch.long, device=device)[:, None]
                attn_next = torch.ones((K, prompt_len + 1), dtype=inputs['attention_mask'].dtype, device=device)
                cache_pos = torch.tensor([prompt_len], dtype=torch.long, device=device)
                out1 = thinker(input_ids=cand_ids_t, attention_mask=attn_next, past_key_values=pkv, cache_position=cache_pos, use_cache=True, return_dict=True)
                lp1 = out1.logits[:, -1, :].float().log_softmax(-1)
                lp_eos = lp1[:, primary_eos]
                mean_lp = 0.5 * (lp_first + lp_eos)  # [K]

                # Head scoring for all K options in one batch
                # Build dummy token tensor of shape [K, 1, HIDDEN_DIM+1] with mean_lp at [..., HIDDEN_DIM]
                tok_feat = torch.zeros((K, 1, HIDDEN_DIM + 1), dtype=torch.float32, device=device)
                tok_feat[:, 0, HIDDEN_DIM] = mean_lp
                tok_mask = torch.ones((K, 1), dtype=torch.bool, device=device)
                a_b = audio_e.unsqueeze(0).expand(K, -1, -1)
                a_mask = torch.ones(a_b.shape[:2], dtype=torch.bool, device=device)
                p_b = prompt_h.unsqueeze(0).expand(K, -1, -1)
                p_mask = torch.ones(p_b.shape[:2], dtype=torch.bool, device=device)
                opt_idx = torch.arange(K, dtype=torch.long, device=device)

                gold = r['gold_index']
                n += 1
                is_corr = int(pred_idx == gold)
                c_greedy += is_corr
                ll1_idx = int(lp_first.argmax().item())
                ll2_idx = int(mean_lp.argmax().item())
                c_ll1 += int(ll1_idx == gold)
                c_ll2 += int(ll2_idx == gold)

                y_greedy.append(is_corr)
                p_ftp.append(top1_p)

                for hn, hmod in heads.items():
                    probs = torch.sigmoid(hmod(tok_feat, tok_mask, a_b, a_mask, p_b, p_mask, opt_idx))
                    rr_idx = int(probs.argmax().item())
                    c_head[hn] += int(rr_idx == gold)
                    p_head[hn].append(float(probs[pred_idx].item()) if pred_idx is not None else 0.0)

                if idx % 250 == 0 or idx == len(rows):
                    dt = max(time.monotonic() - t0, 1e-6)
                    print(
                        f'[{bench}] {idx}/{len(rows)} ({idx/dt:.2f} q/s, {dt:.0f}s) | '
                        f'Greedy={c_greedy/n:.4f} CandLL1={c_ll1/n:.4f} CandLL2={c_ll2/n:.4f} '
                        f'S1_RR={c_head["s1"]/n:.4f} S2_RR={c_head["s2"]/n:.4f}',
                        flush=True,
                    )

        res = {
            'benchmark': bench,
            'model': 'Qwen2.5-Omni-3B',
            'n': n,
            'greedy_acc': round(c_greedy / n, 4),
            'cand_ll_first_tok_acc': round(c_ll1 / n, 4),
            'cand_ll_2tok_mean_acc': round(c_ll2 / n, 4),
            'our_s1_rerank_acc': round(c_head['s1'] / n, 4),
            'our_s2_rerank_acc': round(c_head['s2'] / n, 4),
            'cal_ftp': compute_cal_metrics(y_greedy, p_ftp),
            'cal_s1': compute_cal_metrics(y_greedy, p_head['s1']),
            'cal_s2': compute_cal_metrics(y_greedy, p_head['s2']),
        }
        all_summary[bench] = res
        (OUT_DIR / f'qwen_{bench}_rerank.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
        print(f'=== DONE {bench} ===\n{json.dumps(res, indent=2)}', flush=True)

    (OUT_DIR / 'qwen_all_qa_rerank.json').write_text(json.dumps(all_summary, indent=2), encoding='utf-8')
    print('ALL_QWEN_QA_RERANK_DONE', flush=True)


if __name__ == '__main__':
    main()
