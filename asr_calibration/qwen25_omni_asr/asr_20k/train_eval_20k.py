"""Train & evaluate Proposed (sequential=True + e_transcript, S1 + S2 Calibration-Only),
Linear Probe (head_linear_probe.py), and FTP + Temperature Scaling on 20,000 ASR train samples
(10k GigaSpeech-S + 10k WenetSpeech-S), evaluating ID test (1,024) and OOD asd460 greedy (460).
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
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, '/path/to/workspace/ASR_prompt_only_code')
sys.path.insert(0, '/path/to/workspace/audio_calibration_final/asr_exp')
from model import asr_edit_stats, compute_binary_metrics, read_rows, write_json
from head_asr_text_ctx import AttentionAudioHead

LP_PATH = Path('/path/to/workspace/audio_calibration_final/head_linear_probe.py')
spec = importlib.util.spec_from_file_location('head_linear_probe', str(LP_PATH))
lp_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp_mod)
LinearProbeHead = lp_mod.AttentionAudioHead

EXP_DIR = Path('/path/to/workspace/audio_calibration_final/asr_exp_20k')
NEW_CACHE = EXP_DIR / 'cache'
OLD_CACHE = Path('/path/to/workspace/ASR_prompt_only_code/cache_post_audio_eos')
EMBS_PATH = EXP_DIR / 'asr_transcript_embs_20k.pt'
ASD_CACHE_PATH = EXP_DIR / 'asd460_greedy_feats.pt'
MODEL_PATH = '/path/to/workspace/models/Qwen2.5-Omni-3B'


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prob_to_logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def fit_temperature_scaling(z_tr: torch.Tensor, y_tr: torch.Tensor) -> float:
    w = torch.full((len(z_tr),), 1.0 / len(z_tr), dtype=torch.float64)
    log_T = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.5, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = (w * F.binary_cross_entropy_with_logits(z_tr / torch.exp(log_T), y_tr, reduction='none')).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_T).item())


def apply_ts(probs: list[float], T: float) -> list[float]:
    return [1.0 / (1.0 + math.exp(-prob_to_logit(p) / T)) for p in probs]


def load_split(split: str, embs: dict, use_new_train: bool = False) -> list[dict]:
    rows = []
    for task in ('gigaspeech', 'wenetspeech'):
        cache_dir = (NEW_CACHE / task / 'train') if (use_new_train and split == 'train') else (OLD_CACHE / task / split)
        for r in read_rows(cache_dir):
            ph = r['h_prompt']
            if ph.ndim == 3:
                ph = ph[0]
            ea = r['e']
            if ea.ndim == 3:
                ea = ea[0]
            ftp0 = float(r['ftp0']) if 'ftp0' in r else float(math.exp(float(r['b'][0][0, 1])))
            rows.append({
                'id': r['id'],
                'task': r['task'],
                'h_prompt': ph.half(),
                'h_last': ph[-1].float().clone(),
                'e': ea.half(),
                'cand_embs': [embs[str(c)] for c in r['candidates']],
                'lm_mean_logp': [float(x) for x in r['lm_mean_logp']],
                'ftp0': ftp0,
                'edits': [int(x) for x in r['edits']],
                'ref_len': int(r['ref_len']),
                'best_idx': int(r['best_idx']),
                'has_contrast': bool(r['has_contrast']),
                'y': [float(v) for v in r['y'].tolist()],
            })
    return rows


def collate_utterances(batch_rows: list[dict], device: str, cand_indices: list[int]):
    logps, audios, prompts_h, tembs, ys = [], [], [], [], []
    for r in batch_rows:
        ph = r['h_prompt'].float()
        ea = r['e'].float()
        for ci in cand_indices:
            logps.append(r['lm_mean_logp'][ci])
            audios.append(ea)
            prompts_h.append(ph)
            tembs.append(r['cand_embs'][ci].float())
            ys.append(r['y'][ci])
    mean_logp = torch.tensor(logps, dtype=torch.float32, device=device)
    a_lens = torch.tensor([x.shape[0] for x in audios], device=device)
    a_pad = pad_sequence(audios, batch_first=True).to(device)
    a_mask = torch.arange(a_pad.shape[1], device=device)[None, :] < a_lens[:, None]
    p_lens = torch.tensor([x.shape[0] for x in prompts_h], device=device)
    p_pad = pad_sequence(prompts_h, batch_first=True).to(device)
    p_mask = torch.arange(p_pad.shape[1], device=device)[None, :] < p_lens[:, None]
    t_emb = torch.stack(tembs, dim=0).to(device)
    y_t = torch.tensor(ys, dtype=torch.float32, device=device)
    return mean_logp, a_pad, a_mask, p_pad, p_mask, t_emb, y_t


@torch.no_grad()
def evaluate_proposed(head: AttentionAudioHead, rows: list[dict], device: str, bs: int = 8) -> dict:
    head.eval()
    by_task = {}
    for task in ('gigaspeech', 'wenetspeech'):
        t_rows = [r for r in rows if r['task'] == task]
        all_logits = []
        for i in range(0, len(t_rows), bs):
            sub = t_rows[i : i + bs]
            ml, ap, am, pp, pm, te, _ = collate_utterances(sub, device, [0, 1, 2, 3])
            lg = head(ml, ap, am, pp, pm, transcript_emb=te, sequential=True).reshape(len(sub), 4).cpu().tolist()
            all_logits.extend(lg)
        labels = [int(r['y'][0]) for r in t_rows]
        confs = [1.0 / (1.0 + math.exp(-lg[0])) for lg in all_logits]
        bm = compute_binary_metrics(labels, confs)
        tot_ref = sum(r['ref_len'] for r in t_rows)
        bm['beam1_err'] = round(sum(r['edits'][0] for r in t_rows) / max(1, tot_ref), 4)
        bm['rerank_err'] = round(sum(r['edits'][int(np.argmax(lg))] for r, lg in zip(t_rows, all_logits)) / max(1, tot_ref), 4)
        bm['oracle_err'] = round(sum(r['edits'][r['best_idx']] for r in t_rows) / max(1, tot_ref), 4)
        by_task[task] = bm
    macro = {k: round(float(np.mean([by_task[t][k] for t in ('gigaspeech', 'wenetspeech')])), 4)
             for k in ('auroc', 'accuracy', 'ece_10_bins', 'brier', 'beam1_err', 'rerank_err')}
    return {'gigaspeech': by_task['gigaspeech'], 'wenetspeech': by_task['wenetspeech'], 'macro': macro}


@torch.no_grad()
def evaluate_lp(head: nn.Module, rows: list[dict], device: str, bs: int = 64) -> dict:
    head.eval()
    by_task = {}
    dummy = torch.empty(0, device=device)
    for task in ('gigaspeech', 'wenetspeech'):
        t_rows = [r for r in rows if r['task'] == task]
        confs, labels = [], []
        for i in range(0, len(t_rows), bs):
            sub = t_rows[i : i + bs]
            tok_h = torch.stack([r['h_last'] for r in sub], dim=0).to(device).unsqueeze(1)
            confs.extend(torch.sigmoid(head(tok_h, dummy, dummy, dummy, dummy, dummy, dummy)).cpu().tolist())
            labels.extend([int(r['y'][0]) for r in sub])
        by_task[task] = compute_binary_metrics(labels, confs)
    macro = {k: round(float(np.mean([by_task[t][k] for t in ('gigaspeech', 'wenetspeech')])), 4)
             for k in ('auroc', 'accuracy', 'ece_10_bins', 'brier')}
    return {'gigaspeech': by_task['gigaspeech'], 'wenetspeech': by_task['wenetspeech'], 'macro': macro}


@torch.no_grad()
def load_or_extract_asd460(device: str) -> list[dict]:
    if ASD_CACHE_PATH.exists():
        print(f'Loading cached asd460 greedy features from {ASD_CACHE_PATH}', flush=True)
        return torch.load(ASD_CACHE_PATH, map_location='cpu', weights_only=False)

    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    print('Extracting asd460 greedy features once...', flush=True)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map='cuda:0',
        attn_implementation='sdpa', enable_audio_output=False, local_files_only=True,
    ).eval().requires_grad_(False)
    model.disable_talker()
    thinker = model.thinker
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
    tok = processor.tokenizer
    eos_raw = thinker.generation_config.eos_token_id
    eos0 = eos_raw if isinstance(eos_raw, int) else list(eos_raw)[0]
    audio_eos_id = int(tok.convert_tokens_to_ids('<|audio_eos|>'))
    im_end_id = int(tok.convert_tokens_to_ids('<|im_end|>'))

    state, capture = {}, {'on': False}
    def pre_hook(_m, inputs):
        if not capture['on']:
            return None
        hidden = inputs[0][:, state['start']:, :]
        state['h'] = hidden.detach()
        return (hidden,)
    orig_audio = thinker.get_audio_features
    def cap_audio(*a, **kw):
        if not capture['on']:
            return orig_audio(*a, **kw)
        if 'audio' not in state:
            state['audio'] = orig_audio(*a, **kw).detach()
        return state['audio']
    thinker.lm_head.register_forward_pre_hook(pre_hook)
    thinker.get_audio_features = cap_audio

    manifest = json.loads(Path('/path/to/workspace/datasets/asd460/asd460.json').read_text(encoding='utf-8'))
    greedy_rows = json.loads(Path('/path/to/workspace/uncertainty2026/results_asd460/asd460/qwen/results.json').read_text(encoding='utf-8'))
    greedy_by_id = {r['id']: r for r in greedy_rows}
    prompt_zh = '请逐字转写这段音频中的中文语音内容，只输出转写文本。'

    feats = []
    t0 = time.monotonic()
    for i, row in enumerate(manifest, 1):
        wav, _ = librosa.load(row['audio'], sr=16000, mono=True)
        wav = wav.astype(np.float32)
        msg = [{'role': 'user', 'content': [{'type': 'audio', 'audio': row['audio']}, {'type': 'text', 'text': prompt_zh}]}]
        text = processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
        while isinstance(text, list) and len(text) == 1:
            text = text[0]
        inputs = processor(text=[text], audio=[wav], return_tensors='pt', padding=True).to(device).to(torch.bfloat16)
        prompt_len = inputs.input_ids.shape[1]
        post_audio_start = int((inputs.input_ids[0] == audio_eos_id).nonzero(as_tuple=True)[0][-1].item()) + 1

        state.clear()
        state['start'] = post_audio_start
        capture['on'] = True
        thinker.rope_deltas = None
        _ = thinker(**inputs, use_cache=False, return_dict=True)
        capture['on'] = False
        h_prompt = state['h'][0].half().cpu()
        e_a = state['audio'].half().cpu()
        if e_a.ndim == 3:
            e_a = e_a[0]

        gr = greedy_by_id[row['id']]
        ghyp = gr['hyp']
        ids = tok.encode(ghyp, add_special_tokens=False) or [eos0]
        ids_t = torch.tensor(ids, dtype=torch.long, device=device)
        full_ids = torch.cat([inputs.input_ids, ids_t[None, :]], dim=1)
        step_in = dict(inputs)
        step_in['input_ids'] = full_ids
        step_in['attention_mask'] = torch.ones_like(full_ids)
        thinker.rope_deltas = None
        out = thinker(**step_in, use_cache=False, return_dict=True)
        lp = out.logits[0, prompt_len - 1 : prompt_len - 1 + len(ids), :].float().log_softmax(-1)
        ml = float(lp.gather(1, ids_t[:, None]).mean().item())

        s = tok.encode(ghyp, add_special_tokens=False)[:128] + [im_end_id]
        tids = torch.tensor([s], dtype=torch.long, device=device)
        temb = thinker.get_input_embeddings()(tids)
        tout = thinker.model(attention_mask=torch.ones_like(tids), inputs_embeds=temb, use_cache=False, return_dict=True)
        t_vec = F.normalize(tout[0][:, -1, :].float(), dim=-1)[0].half().cpu()

        _, _, gerr = asr_edit_stats(row['text'], ghyp, 'wenetspeech')
        feats.append({
            'id': row['id'],
            'h_prompt': h_prompt,
            'h_last': h_prompt[-1].float().clone(),
            'e': e_a,
            'ml': ml,
            't_emb': t_vec,
            'ftp0': float(gr['scores']['TOP1']),
            'mtp0': float(math.exp(-float(gr['scores']['LNE']))),
            'y': int(gerr == 0.0),
        })
        if i % 100 == 0 or i == len(manifest):
            print(f'[asd460 extract] {i}/{len(manifest)} ({time.monotonic()-t0:.1f}s)', flush=True)

    torch.save(feats, ASD_CACHE_PATH)
    del model, thinker
    torch.cuda.empty_cache()
    return feats


def run_stage2(init_ckpt: Path, out_dir: Path, train_rows: list[dict], val_rows: list[dict], all_train_logps: torch.Tensor, device: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    head = AttentionAudioHead(selected_train=all_train_logps[:, None], num_heads=4, attention_dropout=0.2).to(device)
    head.load_state_dict(torch.load(init_ckpt, map_location=device, weights_only=False)['state_dict'])

    # Compute capped error resampling weights ONCE on beam-0 from initial checkpoint (matching train_s2_calib.py)
    head.eval()
    weights = []
    with torch.no_grad():
        for i in range(0, len(train_rows), 16):
            sub = train_rows[i : i + 16]
            ml, ap, am, pp, pm, te, y = collate_utterances(sub, device, [0])
            p = torch.sigmoid(head(ml, ap, am, pp, pm, transcript_emb=te, sequential=True))
            err = torch.clamp((p - y).abs(), max=0.75)
            weights.extend((1.0 + 1.5 * err).cpu().tolist())
    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr /= w_arr.sum()

    bce_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(head.parameters(), lr=3e-5, weight_decay=1e-2)
    best_brier = 999.0
    for ep in range(1, 4):
        head.train()
        sampled = np.random.choice(len(train_rows), size=len(train_rows), replace=True, p=w_arr).tolist()
        tot_loss, steps = 0.0, 0
        for i in range(0, len(sampled), 8):
            sub = [train_rows[j] for j in sampled[i : i + 8]]
            ml, ap, am, pp, pm, te, y = collate_utterances(sub, device, [0])
            logits = head(ml, ap, am, pp, pm, transcript_emb=te, sequential=True)
            probs = torch.sigmoid(logits)
            loss = bce_fn(logits, y) + 0.5 * F.mse_loss(probs, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        val_m = evaluate_proposed(head, val_rows, device)
        mac = val_m['macro']
        print(f"[{out_dir.name} ep {ep}/3] loss={tot_loss/steps:.4f} | val_macro AUROC={mac['auroc']:.4f} Acc={mac['accuracy']*100:.2f}% ECE={mac['ece_10_bins']:.4f} Brier={mac['brier']:.4f}", flush=True)
        if mac['brier'] < best_brier:
            best_brier = mac['brier']
            torch.save({'state_dict': head.state_dict(), 'epoch': ep, 'val': val_m}, out_dir / 'best.pt')
    return out_dir / 'best.pt'


def main():
    set_seed(42)
    device = 'cuda'
    print('Loading 20k transcript embeddings & splits...', flush=True)
    embs = torch.load(EMBS_PATH, map_location='cpu', weights_only=False)
    train_rows = load_split('train', embs, use_new_train=True)
    val_rows = load_split('val', embs)
    test_rows = load_split('test', embs)
    print(f'Loaded train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}', flush=True)

    # 1. FTP + Temperature Scaling on 20k train
    tr_ftps = [r['ftp0'] for r in train_rows]
    tr_mtps = [math.exp(r['lm_mean_logp'][0]) for r in train_rows]
    tr_ys = [r['y'][0] for r in train_rows]
    T_ftp = fit_temperature_scaling(torch.tensor([prob_to_logit(p) for p in tr_ftps], dtype=torch.float64), torch.tensor(tr_ys, dtype=torch.float64))
    T_mtp = fit_temperature_scaling(torch.tensor([prob_to_logit(p) for p in tr_mtps], dtype=torch.float64), torch.tensor(tr_ys, dtype=torch.float64))
    print(f'[20k FTP+TS] T_ftp={T_ftp:.4f}, T_mtp={T_mtp:.4f}', flush=True)

    id_ftp = {'ftp_raw': {}, 'ftp_ts': {}, 'mean_tok_prob_ts': {}}
    for task in ('gigaspeech', 'wenetspeech'):
        sub = [r for r in test_rows if r['task'] == task]
        ys = [int(r['y'][0]) for r in sub]
        ftps = [r['ftp0'] for r in sub]
        mtps = [math.exp(r['lm_mean_logp'][0]) for r in sub]
        id_ftp['ftp_raw'][task] = compute_binary_metrics(ys, ftps)
        id_ftp['ftp_ts'][task] = compute_binary_metrics(ys, apply_ts(ftps, T_ftp))
        id_ftp['mean_tok_prob_ts'][task] = compute_binary_metrics(ys, apply_ts(mtps, T_mtp))
    for m in id_ftp:
        id_ftp[m]['macro'] = {k: round(float(np.mean([id_ftp[m][t][k] for t in ('gigaspeech', 'wenetspeech')])), 4)
                              for k in ('auroc', 'accuracy', 'ece_10_bins', 'brier')}

    # 2. Linear Probe on 20k train
    sel_tr = torch.tensor([r['lm_mean_logp'][0] for r in train_rows], dtype=torch.float32)[:, None]
    lp_head = LinearProbeHead(selected_train=sel_tr).to(device)
    lp_opt = torch.optim.AdamW(lp_head.parameters(), lr=3e-4, weight_decay=1e-2)
    bce_fn = nn.BCEWithLogitsLoss()
    dummy = torch.empty(0, device=device)
    lp_dir = EXP_DIR / 'runs_lp'
    lp_dir.mkdir(parents=True, exist_ok=True)
    best_lp_auroc = -1.0
    for ep in range(1, 9):
        lp_head.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        tot_loss, steps = 0.0, 0
        for i in range(0, len(order), 8):
            sub = [train_rows[j] for j in order[i : i + 8]]
            tok_h = torch.stack([r['h_last'] for r in sub], dim=0).to(device).unsqueeze(1)
            y = torch.tensor([r['y'][0] for r in sub], dtype=torch.float32, device=device)
            loss = bce_fn(lp_head(tok_h, dummy, dummy, dummy, dummy, dummy, dummy), y)
            lp_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lp_head.parameters(), 1.0)
            lp_opt.step()
            tot_loss += float(loss.item())
            steps += 1
        vm = evaluate_lp(lp_head, val_rows, device)
        mac = vm['macro']
        print(f"[LP 20k ep {ep}/8] loss={tot_loss/steps:.4f} | val_macro AUROC={mac['auroc']:.4f} Acc={mac['accuracy']*100:.2f}% ECE={mac['ece_10_bins']:.4f} Brier={mac['brier']:.4f}", flush=True)
        torch.save({'state_dict': lp_head.state_dict(), 'epoch': ep, 'val': vm}, lp_dir / 'last.pt')
        if mac['auroc'] > best_lp_auroc:
            best_lp_auroc = mac['auroc']
            torch.save({'state_dict': lp_head.state_dict(), 'epoch': ep, 'val': vm}, lp_dir / 'best.pt')

    # 3. Proposed Stage 1 on 20k train (4 beams + e_transcript)
    all_train_logps = torch.tensor([lp for r in train_rows for lp in r['lm_mean_logp']], dtype=torch.float32)
    prop = AttentionAudioHead(selected_train=all_train_logps[:, None], num_heads=4, attention_dropout=0.2).to(device)
    opt = torch.optim.AdamW(prop.parameters(), lr=3e-4, weight_decay=1e-2)
    s1_dir = EXP_DIR / 'runs_s1'
    s1_dir.mkdir(parents=True, exist_ok=True)
    best_s1 = -1.0
    for ep in range(1, 9):
        prop.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        tot_loss, steps = 0.0, 0
        for i in range(0, len(order), 8):
            sub = [train_rows[j] for j in order[i : i + 8]]
            ml, ap, am, pp, pm, te, y = collate_utterances(sub, device, [0, 1, 2, 3])
            logits = prop(ml, ap, am, pp, pm, transcript_emb=te, sequential=True)
            loss = bce_fn(logits, y)
            lg4 = logits.reshape(len(sub), 4)
            ce_losses = [F.cross_entropy(lg4[bi : bi + 1], torch.tensor([r['best_idx']], device=device))
                         for bi, r in enumerate(sub) if r['has_contrast']]
            if ce_losses:
                loss = loss + 0.3 * torch.stack(ce_losses).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prop.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        vm = evaluate_proposed(prop, val_rows, device)
        mac = vm['macro']
        print(f"[S1 20k ep {ep}/8] loss={tot_loss/steps:.4f} | val_macro AUROC={mac['auroc']:.4f} Acc={mac['accuracy']*100:.2f}% ECE={mac['ece_10_bins']:.4f} Brier={mac['brier']:.4f}", flush=True)
        torch.save({'state_dict': prop.state_dict(), 'epoch': ep, 'val': vm}, s1_dir / 'last.pt')
        if mac['auroc'] > best_s1:
            best_s1 = mac['auroc']
            torch.save({'state_dict': prop.state_dict(), 'epoch': ep, 'val': vm}, s1_dir / 'best.pt')

    # 4. Proposed Stage 2 Calibration-Only (from s1/last.pt and s1/best.pt)
    s2_from_last = run_stage2(s1_dir / 'last.pt', EXP_DIR / 'runs_s2_from_last', train_rows, val_rows, all_train_logps, device)
    s2_from_best = run_stage2(s1_dir / 'best.pt', EXP_DIR / 'runs_s2_from_best', train_rows, val_rows, all_train_logps, device)

    # 5. Evaluate all on ID Test (1,024)
    def load_prop(ckpt):
        h = AttentionAudioHead(selected_train=all_train_logps[:, None], num_heads=4, attention_dropout=0.2).to(device)
        h.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)['state_dict'])
        return h
    def load_lp_ckpt(ckpt):
        h = LinearProbeHead(selected_train=sel_tr).to(device)
        h.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)['state_dict'])
        return h

    prop_heads = {
        's1_best': load_prop(s1_dir / 'best.pt'),
        's1_last': load_prop(s1_dir / 'last.pt'),
        's2_from_last': load_prop(s2_from_last),
        's2_from_best': load_prop(s2_from_best),
    }
    lp_heads = {'lp_best': load_lp_ckpt(lp_dir / 'best.pt'), 'lp_last': load_lp_ckpt(lp_dir / 'last.pt')}

    id_res = {
        **id_ftp,
        **{k: evaluate_lp(h, test_rows, device) for k, h in lp_heads.items()},
        **{k: evaluate_proposed(h, test_rows, device) for k, h in prop_heads.items()},
    }

    # 6. Evaluate all on asd460 OOD Greedy (460)
    asd_feats = load_or_extract_asd460(device)
    asd_ys = [f['y'] for f in asd_feats]
    asd_ftps = [f['ftp0'] for f in asd_feats]
    asd_mtps = [f['mtp0'] for f in asd_feats]
    asd_res = {
        'ftp_raw': compute_binary_metrics(asd_ys, asd_ftps),
        'ftp_ts': compute_binary_metrics(asd_ys, apply_ts(asd_ftps, T_ftp)),
        'mean_tok_prob_ts': compute_binary_metrics(asd_ys, apply_ts(asd_mtps, T_mtp)),
    }
    with torch.no_grad():
        for name, h in lp_heads.items():
            h.eval()
            tok_h = torch.stack([f['h_last'] for f in asd_feats], dim=0).to(device).unsqueeze(1)
            confs = torch.sigmoid(h(tok_h, dummy, dummy, dummy, dummy, dummy, dummy)).cpu().tolist()
            asd_res[name] = compute_binary_metrics(asd_ys, confs)
        for name, h in prop_heads.items():
            h.eval()
            confs = []
            for f in asd_feats:
                ml = torch.tensor([f['ml']], dtype=torch.float32, device=device)
                ea = f['e'].float().unsqueeze(0).to(device)
                am = torch.ones(ea.shape[:2], dtype=torch.bool, device=device)
                hp = f['h_prompt'].float().unsqueeze(0).to(device)
                pm = torch.ones(hp.shape[:2], dtype=torch.bool, device=device)
                te = f['t_emb'].float().unsqueeze(0).to(device)
                lg = h(ml, ea, am, hp, pm, transcript_emb=te, sequential=True)
                confs.append(float(torch.sigmoid(lg).item()))
            asd_res[name] = compute_binary_metrics(asd_ys, confs)

    final = {'n_train': len(train_rows), 'T_ftp': round(T_ftp, 6), 'T_mtp': round(T_mtp, 6),
             'id_test': id_res, 'asd460_ood_greedy': asd_res}
    write_json(EXP_DIR / 'final_20k_results.json', final)
    print('ASR_20K_ALL_DONE', json.dumps(final, indent=2), flush=True)


if __name__ == '__main__':
    main()
