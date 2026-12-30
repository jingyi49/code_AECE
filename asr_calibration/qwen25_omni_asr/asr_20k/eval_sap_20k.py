"""Evaluate 20k-trained ASR confidence heads (Proposed s1/s2 + Linear Probe + FTP+TS)
and 4k-trained heads on full SAP Dev (61 speakers, 21,254 utterances).
Reuses exact Qwen2.5-Omni-3B greedy transcripts & baseline scores from results_sap/qwen/results.jsonl
with zero-modification streaming from nested tarballs and per-utterance JSONL resume.
"""
import importlib.util
import io
import json
import math
import sys
import tarfile
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

sys.path.insert(0, '/path/to/workspace/ASR_prompt_only_code')
sys.path.insert(0, '/path/to/workspace/audio_calibration_final/asr_exp')
from model import compute_binary_metrics, read_rows, write_json
from head_asr_text_ctx import AttentionAudioHead

LP_PATH = Path('/path/to/workspace/audio_calibration_final/head_linear_probe.py')
spec = importlib.util.spec_from_file_location('head_linear_probe', str(LP_PATH))
lp_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp_mod)
LinearProbeHead = lp_mod.AttentionAudioHead

EXP_20K = Path('/path/to/workspace/audio_calibration_final/asr_exp_20k')
EXP_4K = Path('/path/to/workspace/audio_calibration_final/asr_exp')
OUT_DIR = EXP_20K / 'sap_eval'
SAP_INDEX = Path('/path/to/workspace/datasets/SAP/sap_dev_index.json')
QWEN_SAP_JSONL = Path('/path/to/workspace/uncertainty2026/results_sap/qwen/results.jsonl')
MODEL_PATH = '/path/to/workspace/models/Qwen2.5-Omni-3B'
ASR_PROMPT = 'Transcribe the speech in this audio verbatim in English. Output only the transcription text.'


def prob_to_logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def apply_ts(probs: list[float], T: float) -> list[float]:
    return [1.0 / (1.0 + math.exp(-prob_to_logit(p) / T)) for p in probs]


def load_prop_head(ckpt_path: Path, device: str) -> AttentionAudioHead:
    sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)['state_dict']
    h = AttentionAudioHead(num_heads=4, attention_dropout=0.2).to(device)
    h.load_state_dict(sd)
    h.eval()
    return h


def load_lp_head(ckpt_path: Path, device: str) -> torch.nn.Module:
    sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)['state_dict']
    h = LinearProbeHead().to(device)
    h.load_state_dict(sd)
    h.eval()
    return h


def main():
    device = 'cuda'
    t0 = time.monotonic()

    # Load temperature scaling params from 20k results
    res_20k = json.loads((EXP_20K / 'final_20k_results.json').read_text(encoding='utf-8'))
    T_ftp = float(res_20k['T_ftp'])
    T_mtp = float(res_20k['T_mtp'])

    # Load all 21,254 Qwen SAP results
    qwen_rows = {}
    for line in QWEN_SAP_JSONL.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            qwen_rows[r['filename']] = r
    print(f'Loaded {len(qwen_rows)} Qwen SAP Dev entries (T_ftp={T_ftp}, T_mtp={T_mtp})', flush=True)

    # Instant zero-GPU FTP + TS summary
    q_list = list(qwen_rows.values())
    ys_all = [int(r['correct']) for r in q_list]
    ftp_raw = [float(r['scores']['FTP']) for r in q_list]
    mtp_raw = [float(math.exp(-float(r['scores']['LNE']))) for r in q_list]
    ptrue_raw = [float(r['scores']['P(True)']) for r in q_list]
    print('Instant SAP (n=21254) FTP_raw:', compute_binary_metrics(ys_all, ftp_raw), flush=True)
    print('Instant SAP (n=21254) FTP_TS :', compute_binary_metrics(ys_all, apply_ts(ftp_raw, T_ftp)), flush=True)
    print('Instant SAP (n=21254) MTP_TS :', compute_binary_metrics(ys_all, apply_ts(mtp_raw, T_mtp)), flush=True)

    # Load heads
    prop_heads = {
        '20k_s1_best': load_prop_head(EXP_20K / 'runs_s1' / 'best.pt', device),
        '20k_s1_last': load_prop_head(EXP_20K / 'runs_s1' / 'last.pt', device),
        '20k_s2_from_last': load_prop_head(EXP_20K / 'runs_s2_from_last' / 'best.pt', device),
        '20k_s2_from_best': load_prop_head(EXP_20K / 'runs_s2_from_best' / 'best.pt', device),
        '4k_s1_best': load_prop_head(EXP_4K / 'runs_s1' / 'best.pt', device),
        '4k_s2_best': load_prop_head(EXP_4K / 'runs_s2_bcebrier' / 'best.pt', device),
    }
    lp_heads = {
        '20k_lp_best': load_lp_head(EXP_20K / 'runs_lp' / 'best.pt', device),
        '20k_lp_last': load_lp_head(EXP_20K / 'runs_lp' / 'last.pt', device),
        '4k_lp_best': load_lp_head(EXP_4K / 'runs_linear_probe' / 'best.pt', device),
    }

    # Check resume state
    scores_jsonl = OUT_DIR / 'sap_scores.jsonl'
    done = {}
    if scores_jsonl.exists():
        for line in scores_jsonl.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                done[r['filename']] = r
        print(f'Resuming SAP eval with {len(done)}/{len(qwen_rows)} already scored', flush=True)

    todo_fnames = set(qwen_rows.keys()) - set(done.keys())
    if todo_fnames:
        print('Loading Qwen2.5-Omni-3B...', flush=True)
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
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else im_end_id)

        # Pre-encode all unique hyp strings in batches (fast Text Transformer)
        unique_hyps = sorted({qwen_rows[fn]['hyp'] for fn in todo_fnames})
        print(f'Pre-encoding {len(unique_hyps)} unique SAP greedy transcripts...', flush=True)
        hyp_embs = {}
        with torch.inference_mode():
            for i in range(0, len(unique_hyps), 64):
                bt = unique_hyps[i : i + 64]
                seqs = [tok.encode(t, add_special_tokens=False)[:128] + [im_end_id] for t in bt]
                max_len = max(len(s) for s in seqs)
                ids_b = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
                amask_b = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
                lpos = []
                for j, s in enumerate(seqs):
                    ids_b[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    amask_b[j, : len(s)] = 1
                    lpos.append(len(s) - 1)
                emb_b = thinker.get_input_embeddings()(ids_b)
                out_b = thinker.model(attention_mask=amask_b, inputs_embeds=emb_b, use_cache=False, return_dict=True)
                idx_b = torch.tensor(lpos, dtype=torch.long, device=device)
                lh = out_b[0][torch.arange(len(seqs), device=device), idx_b, :].float()
                normed = F.normalize(lh, dim=-1).half().cpu()
                for t, vec in zip(bt, normed):
                    hyp_embs[t] = vec
        print(f'Encoded {len(hyp_embs)} unique transcripts ({time.monotonic()-t0:.1f}s)', flush=True)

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

        speakers = json.loads(SAP_INDEX.read_text(encoding='utf-8'))
        by_outer = {}
        for spk in speakers:
            by_outer.setdefault(spk['outer_tar'], []).append(spk)

        dummy = torch.empty(0, device=device)
        t_eval = time.monotonic()
        n_new = 0
        f_out = scores_jsonl.open('a', encoding='utf-8')
        try:
            with torch.inference_mode():
                for outer_tar_path, spk_list in by_outer.items():
                    needed_spks = {
                        s['inner_tar']: s
                        for s in spk_list
                        if any(u['filename'] in todo_fnames for u in s['utterances'])
                    }
                    if not needed_spks:
                        continue
                    with tarfile.open(outer_tar_path, 'r') as outer_tf:
                        for member in outer_tf:
                            if member.name not in needed_spks:
                                continue
                            spk = needed_spks[member.name]
                            utt_set = {u['filename'] for u in spk['utterances'] if u['filename'] in todo_fnames}
                            if not utt_set:
                                continue
                            inner_f = outer_tf.extractfile(member)
                            if inner_f is None:
                                continue
                            with tarfile.open(fileobj=inner_f, mode='r:*') as inner_tf:
                                for wm in inner_tf:
                                    fname = Path(wm.name).name
                                    if fname not in utt_set:
                                        continue
                                    wf = inner_tf.extractfile(wm)
                                    if wf is None:
                                        continue
                                    wav, sr = sf.read(io.BytesIO(wf.read()), dtype='float32')
                                    if wav.ndim > 1:
                                        wav = wav.mean(axis=1)
                                    if wav.size == 0 or not np.all(np.isfinite(wav)):
                                        continue
                                    if sr != 16000:
                                        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
                                    if len(wav) < 1600:
                                        continue
                                    if len(wav) > 30 * 16000:
                                        wav = wav[: 30 * 16000]

                                    qr = qwen_rows[fname]
                                    ghyp = qr['hyp']
                                    msg = [{'role': 'user', 'content': [{'type': 'audio', 'audio': fname}, {'type': 'text', 'text': ASR_PROMPT}]}]
                                    text = processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
                                    while isinstance(text, list) and len(text) == 1:
                                        text = text[0]
                                    raw_in = processor(text=[text], audio=[wav], return_tensors='pt', padding=True, use_audio_in_video=False).to(device)
                                    inputs = {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in raw_in.items()}
                                    prompt_len = inputs['input_ids'].shape[1]
                                    post_audio_start = int((inputs['input_ids'][0] == audio_eos_id).nonzero(as_tuple=True)[0][-1].item()) + 1

                                    # Pass 1: Prompt-only (captures h_prompt & audio features)
                                    state.clear()
                                    state['start'] = post_audio_start
                                    capture['on'] = True
                                    thinker.rope_deltas = None
                                    _ = thinker(**inputs, use_cache=False, return_dict=True)
                                    h_prompt = state['h'].float()
                                    e_a = state['audio'].float()
                                    if e_a.ndim == 2:
                                        e_a = e_a.unsqueeze(0)
                                    pmask = torch.ones(h_prompt.shape[:2], dtype=torch.bool, device=device)
                                    amask = torch.ones(e_a.shape[:2], dtype=torch.bool, device=device)
                                    h_last = h_prompt[:, -1:, :]

                                    # Pass 2: Teacher-force greedy hyp (reuses cached audio features; slices lm_head at prompt_len-1)
                                    ids = tok.encode(ghyp, add_special_tokens=False) or [eos0]
                                    ids_t = torch.tensor(ids, dtype=torch.long, device=device)
                                    step_in = dict(inputs)
                                    step_in['input_ids'] = torch.cat([inputs['input_ids'], ids_t[:-1][None, :]], dim=1) if len(ids) > 1 else inputs['input_ids']
                                    step_in['attention_mask'] = torch.ones_like(step_in['input_ids'])
                                    state['start'] = prompt_len - 1
                                    thinker.rope_deltas = None
                                    out = thinker(**step_in, use_cache=False, return_dict=True)
                                    capture['on'] = False
                                    lp = out.logits[0].float().log_softmax(-1)
                                    ml = lp.gather(1, ids_t[:, None]).mean().reshape(1)
                                    t_emb = hyp_embs[ghyp].float().unsqueeze(0).to(device)

                                    confs = {}
                                    for name, h in lp_heads.items():
                                        confs[name] = round(float(torch.sigmoid(h(h_last, dummy, dummy, dummy, dummy, dummy, dummy)).item()), 6)
                                    for name, h in prop_heads.items():
                                        confs[name] = round(float(torch.sigmoid(h(ml, e_a, amask, h_prompt, pmask, transcript_emb=t_emb, sequential=True)).item()), 6)

                                    rec = {
                                        'filename': fname,
                                        'etiology': qr.get('etiology', 'Unknown'),
                                        'correct': int(qr['correct']),
                                        'confs': confs,
                                    }
                                    f_out.write(json.dumps(rec) + '\n')
                                    done[fname] = rec
                                    n_new += 1
                                    if n_new % 500 == 0 or n_new == len(todo_fnames):
                                        f_out.flush()
                                        dt = max(time.monotonic() - t_eval, 1e-6)
                                        print(f'[SAP eval] {len(done)}/{len(qwen_rows)} (+{n_new}/{len(todo_fnames)}, {n_new/dt:.2f} utt/s, elapsed={dt:.0f}s)', flush=True)
        finally:
            f_out.close()

    # Final full summary across all done records
    ordered = [done[fn] for fn in qwen_rows if fn in done]
    ys = [r['correct'] for r in ordered]
    ftps = [float(qwen_rows[r['filename']]['scores']['FTP']) for r in ordered]
    mtps = [float(math.exp(-float(qwen_rows[r['filename']]['scores']['LNE']))) for r in ordered]
    ptrues = [float(qwen_rows[r['filename']]['scores']['P(True)']) for r in ordered]

    summary = {
        'n': len(ordered),
        'base_accuracy': round(float(np.mean(ys)), 4),
        'overall': {
            'P(True)': compute_binary_metrics(ys, ptrues),
            'ftp_raw': compute_binary_metrics(ys, ftps),
            'ftp_ts_20k': compute_binary_metrics(ys, apply_ts(ftps, T_ftp)),
            'mean_tok_prob_ts_20k': compute_binary_metrics(ys, apply_ts(mtps, T_mtp)),
        },
        'by_etiology': {},
    }
    head_names = list(ordered[0]['confs'].keys())
    for name in head_names:
        summary['overall'][name] = compute_binary_metrics(ys, [r['confs'][name] for r in ordered])

    etiologies = sorted({r['etiology'] for r in ordered})
    for et in etiologies:
        sub = [r for r in ordered if r['etiology'] == et]
        sub_y = [r['correct'] for r in sub]
        if len(set(sub_y)) < 2:
            continue
        sub_ftp = [float(qwen_rows[r['filename']]['scores']['FTP']) for r in sub]
        summary['by_etiology'][et] = {
            'n': len(sub),
            'base_accuracy': round(float(np.mean(sub_y)), 4),
            'ftp_ts_20k': compute_binary_metrics(sub_y, apply_ts(sub_ftp, T_ftp)),
            **{name: compute_binary_metrics(sub_y, [r['confs'][name] for r in sub])
               for name in ('20k_lp_best', '20k_s1_best', '20k_s2_from_best', '4k_s2_best') if name in head_names},
        }

    write_json(OUT_DIR / 'sap_eval_summary.json', summary)
    print('SAP_20K_EVAL_DONE', json.dumps(summary['overall'], indent=2), flush=True)


if __name__ == '__main__':
    main()
