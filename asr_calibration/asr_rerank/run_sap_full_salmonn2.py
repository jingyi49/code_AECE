"""Full SAP Dev (21,255 utterances, 61 speakers, 5 etiologies) 4-Beam ASR Reranking
for SALMONN-2-8B (D=4096) + 20k-trained AttentionAudioHead (s1_best, s1_last, s2_from_best, s2_from_last).
Streams audio directly from nested tarballs (0 extra disk space) with per-utterance JSONL resume.
"""
import argparse
import io
import json
import os
import re
import sys
import tarfile
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, '/path/to/workspace/ASR_prompt_only_code')
sys.path.insert(0, '/path/to/workspace/audio_calibration_final/asr_exp_multi')
sys.path.insert(0, '/path/to/workspace/uncertainty2026')
from head_asr_dim import AttentionAudioHead
from model import asr_edit_stats

SAP_INDEX = Path('/path/to/workspace/datasets/SAP/sap_dev_index.json')
EXP_S2 = Path('/path/to/workspace/audio_calibration_final/asr_exp_salmonn2')
OUT_DIR = Path('/path/to/workspace/audio_calibration_final/asr_rerank_exp')
ASR_PROMPT = 'Transcribe the speech in this audio verbatim in English. Output only the transcription text.'
DEVICE = 'cuda:0'
MAX_NEW_TOKENS = 128


def norm_en_chars(text: str) -> str:
    t = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    return re.sub(r"\s+", " ", t).strip()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def char_edit_stats(ref: str, hyp: str):
    r = norm_en_chars(ref)
    h = norm_en_chars(hyp)
    return levenshtein(r, h), len(r)


def decode_wav_bytes(raw_bytes: bytes) -> np.ndarray:
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype='float32', always_2d=False)
    if data.ndim == 2:
        data = data.mean(axis=1)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if sr != 16000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
    return data.astype(np.float32)


def load_heads(device: str) -> dict[str, torch.nn.Module]:
    heads = {}
    for name, rel in [
        ('s1_best', 'runs_s1/best.pt'),
        ('s1_last', 'runs_s1/last.pt'),
        ('s2_from_best', 'runs_s2_from_best/best.pt'),
        ('s2_from_last', 'runs_s2_from_last/best.pt'),
    ]:
        p = EXP_S2 / rel
        if p.exists():
            h = AttentionAudioHead(hidden_dim=4096, audio_dim=4096, num_heads=4, attention_dropout=0.2).to(device).eval()
            sd = torch.load(p, map_location='cpu', weights_only=False)['state_dict']
            h.load_state_dict(sd, strict=True)
            heads[name] = h
    return heads


def summarize(records: list[dict], head_names: list[str]) -> dict:
    def agg(key: str):
        w_ed = sum(r['picks'][key]['w_ed'] for r in records)
        c_ed = sum(r['picks'][key]['c_ed'] for r in records)
        w_ref = sum(r['ref_words'] for r in records)
        c_ref = sum(r['ref_chars'] for r in records)
        em = sum(int(r['picks'][key]['w_ed'] == 0) for r in records)
        return {
            'n': len(records),
            'cer_micro': round(c_ed / max(c_ref, 1), 4),
            'wer_micro': round(w_ed / max(w_ref, 1), 4),
            'exact_match': round(em / max(len(records), 1), 4),
            'tot_char_edits': int(c_ed),
            'tot_ref_chars': int(c_ref),
            'tot_word_edits': int(w_ed),
            'tot_ref_words': int(w_ref),
        }

    keys = ['beam0_top1', 'mean_logp_top1', 'oracle_wer', 'oracle_cer'] + [f'rerank_{hn}' for hn in head_names]
    out = {
        'model': 'SALMONN-2-8B',
        'dataset': 'SAP_Dev_Full',
        'n': len(records),
        'overall': {k: agg(k) for k in keys},
        'by_etiology': {},
    }
    by_et = {}
    for r in records:
        by_et.setdefault(r['etiology'], []).append(r)
    for et, erows in sorted(by_et.items()):
        out['by_etiology'][et] = {
            k: {
                'n': len(erows),
                'cer_micro': round(sum(r['picks'][k]['c_ed'] for r in erows) / max(sum(r['ref_chars'] for r in erows), 1), 4),
                'wer_micro': round(sum(r['picks'][k]['w_ed'] for r in erows) / max(sum(r['ref_words'] for r in erows), 1), 4),
            }
            for k in ['beam0_top1', 'rerank_s2_from_best', 'oracle_cer']
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_DIR / 'sap_full_salmonn2.jsonl'
    summary_path = OUT_DIR / 'sap_full_rerank_salmonn2.json'

    t0 = time.monotonic()
    speakers = json.loads(SAP_INDEX.read_text(encoding='utf-8'))
    total_target = sum(len(s['utterances']) for s in speakers)
    if args.limit is not None:
        total_target = min(total_target, args.limit)

    done = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                done[r['filename']] = r
    print(f'[SAP_FULL_S2] total={total_target}, already_done={len(done)}, todo={max(0, total_target - len(done))}', flush=True)

    heads = load_heads(DEVICE)
    head_names = list(heads.keys())
    print(f'[SAP_FULL_S2] Loaded heads: {head_names}', flush=True)

    if len(done) < total_target:
        from run_asr_uncertainty import Salmonn2ASRRunner
        runner = Salmonn2ASRRunner()
        model = runner.model
        llm = model.base_llm
        tok = runner.tokenizer
        eos_set = runner.eos_set
        eos0 = int(runner.eos0)
        im_end = int(tok.convert_tokens_to_ids('<|im_end|>'))
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else im_end)
        vstart_id = model.config.qwen_config.get('vision_start_token_id', 151652)
        emb_layer = llm.get_input_embeddings()
        text_model = llm.model
        dev = next(text_model.parameters()).device

        state = {'on': False}

        def pre_lm(_m, ins):
            if state['on']:
                state['h'] = ins[0].detach()
        llm.lm_head.register_forward_pre_hook(pre_lm)

        orig_enc = model.encode_audio
        def cap_enc(*a, **kw):
            ae, al = orig_enc(*a, **kw)
            if state['on'] and 'audio' not in state:
                state['audio'] = ae[:, : int(al[0]), :].detach()
            return ae, al
        model.encode_audio = cap_enc

        @torch.inference_mode()
        def process_one(wav: np.ndarray, ref: str, fname: str, spk_id: str, etiology: str) -> dict:
            msgs = [{'role': 'user', 'content': f'{runner.ph}{ASR_PROMPT}'}]
            inputs = runner._prep(wav, msgs)
            vpos = (inputs['input_ids'][0] == vstart_id).nonzero(as_tuple=True)[0][-1].item()
            n_post = int(inputs['input_ids'].shape[1] - 1 - vpos)

            # 1. 4-beam generation
            state['on'] = False
            gen_out = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=4, num_return_sequences=4,
                eos_token_id=runner.eos_ids, pad_token_id=eos0, return_dict_in_generate=True, output_scores=False,
            )
            cands = []
            for b in range(4):
                tr = []
                for tid in gen_out.sequences[b].tolist():
                    if tid in eos_set:
                        break
                    tr.append(tid)
                cands.append(runner.processor.decode(tr, clean_response=True).strip())

            # 2. Prompt forward to capture h_prompt, e_audio, pe/pm
            state.clear()
            state['on'] = True
            pe, pm = model.prepare_multimodal_inputs(**inputs)
            _ = llm(inputs_embeds=pe, attention_mask=pm, use_cache=False, return_dict=True)
            state['on'] = False
            h_prompt = state['h'][0, -n_post:, :].float()
            e_audio = state['audio'][0].float()

            # 3. Batched 4-beam teacher-forcing for exact lm_mean_logp
            P_exp = pe.shape[1]
            tf_seqs = [tok.encode(c, add_special_tokens=False)[:MAX_NEW_TOKENS] + [eos0] for c in cands]
            max_ext = max(len(s) - 1 for s in tf_seqs)
            bat_emb = torch.zeros((4, P_exp + max_ext, pe.shape[-1]), dtype=pe.dtype, device=pe.device)
            bat_mask = torch.zeros((4, P_exp + max_ext), dtype=pm.dtype, device=pe.device)
            for b, s in enumerate(tf_seqs):
                bat_emb[b, :P_exp] = pe[0]
                bat_mask[b, :P_exp] = pm[0]
                if len(s) > 1:
                    bat_emb[b, P_exp:P_exp + len(s) - 1] = emb_layer(torch.tensor(s[:-1], dtype=torch.long, device=pe.device))
                    bat_mask[b, P_exp:P_exp + len(s) - 1] = 1
            t_out = llm(inputs_embeds=bat_emb, attention_mask=bat_mask, use_cache=False, return_dict=True)
            ml_list = []
            for b, s in enumerate(tf_seqs):
                ids_t = torch.tensor(s, dtype=torch.long, device=pe.device)
                lp = t_out.logits[b, P_exp - 1:P_exp - 1 + len(s), :].float().log_softmax(-1)
                ml_list.append(float(lp.gather(1, ids_t[:, None]).mean().item()))
            del t_out, bat_emb, pe

            # 4. Batched 4-candidate independent Text-Transformer transcript embeddings (<|im_end|>)
            emb_seqs = [torch.tensor(tok.encode(c, add_special_tokens=False)[:MAX_NEW_TOKENS] + [im_end], dtype=torch.long, device=dev) for c in cands]
            t_ids = pad_sequence(emb_seqs, batch_first=True, padding_value=pad_id)
            lpos = torch.tensor([len(s) - 1 for s in emb_seqs], device=dev)
            t_mask = (torch.arange(t_ids.shape[1], device=dev)[None, :] <= lpos[:, None]).to(torch.long)
            emb_out = text_model(attention_mask=t_mask, inputs_embeds=emb_layer(t_ids), use_cache=False, return_dict=True)
            t_embs = F.normalize(emb_out[0][torch.arange(4, device=dev), lpos, :].float(), dim=-1)

            # 5. Score all 4 beams with each head
            h_p4 = h_prompt.unsqueeze(0).expand(4, -1, -1).to(DEVICE)
            e_a4 = e_audio.unsqueeze(0).expand(4, -1, -1).to(DEVICE)
            pm4 = torch.ones(h_p4.shape[:2], dtype=torch.bool, device=DEVICE)
            am4 = torch.ones(e_a4.shape[:2], dtype=torch.bool, device=DEVICE)
            ml_t = torch.tensor(ml_list, dtype=torch.float32, device=DEVICE)

            w_stats = [asr_edit_stats(ref, c, 'gigaspeech') for c in cands]
            c_stats = [char_edit_stats(ref, c) for c in cands]
            ref_words = w_stats[0][1]
            ref_chars = c_stats[0][1]

            def pack(i: int):
                return {'idx': int(i), 'w_ed': int(w_stats[i][0]), 'c_ed': int(c_stats[i][0])}

            best_w = min(range(4), key=lambda i: (w_stats[i][0], i))
            best_c = min(range(4), key=lambda i: (c_stats[i][0], i))
            best_ml = max(range(4), key=lambda i: ml_list[i])
            picks = {
                'beam0_top1': pack(0),
                'mean_logp_top1': pack(best_ml),
                'oracle_wer': pack(best_w),
                'oracle_cer': pack(best_c),
            }
            for hn, hmod in heads.items():
                ps = hmod(ml_t, e_a4, am4, h_p4, pm4, transcript_emb=t_embs.to(DEVICE), sequential=True).sigmoid().cpu().tolist()
                bi = max(range(4), key=lambda i: ps[i])
                picks[f'rerank_{hn}'] = pack(bi)

            return {
                'filename': fname,
                'speaker_id': spk_id,
                'etiology': etiology,
                'ref_words': int(ref_words),
                'ref_chars': int(ref_chars),
                'picks': picks,
            }

        by_outer = {}
        for spk in speakers:
            by_outer.setdefault(spk['outer_tar'], []).append(spk)

        n_new = 0
        t_eval = time.monotonic()
        f_out = jsonl_path.open('a', encoding='utf-8')
        try:
            for outer_tar_path, spk_list in by_outer.items():
                needed_spks = {
                    s['inner_tar']: s
                    for s in spk_list
                    if any(u['filename'] not in done for u in s['utterances'])
                }
                if not needed_spks:
                    continue
                with tarfile.open(outer_tar_path, 'r') as outer_tf:
                    for member in outer_tf:
                        if member.name not in needed_spks:
                            continue
                        spk = needed_spks[member.name]
                        utt_map = {u['filename']: u['text'] for u in spk['utterances'] if u['filename'] not in done}
                        if not utt_map:
                            continue
                        inner_f = outer_tf.extractfile(member)
                        if inner_f is None:
                            continue
                        with tarfile.open(fileobj=inner_f, mode='r:*') as inner_tf:
                            for wm in inner_tf:
                                if args.limit is not None and len(done) >= args.limit:
                                    break
                                fname = Path(wm.name).name
                                if fname not in utt_map:
                                    continue
                                wf = inner_tf.extractfile(wm)
                                if wf is None:
                                    continue
                                wav = decode_wav_bytes(wf.read())
                                rec = process_one(wav, utt_map[fname], fname, spk['speaker_id'], spk['etiology'])
                                f_out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                                done[fname] = rec
                                n_new += 1
                                if n_new % 200 == 0 or len(done) >= total_target:
                                    f_out.flush()
                                    dt = max(time.monotonic() - t_eval, 1e-6)
                                    b0_c = sum(r['picks']['beam0_top1']['c_ed'] for r in done.values()) / max(sum(r['ref_chars'] for r in done.values()), 1)
                                    s2_c = sum(r['picks']['rerank_s2_from_best']['c_ed'] for r in done.values()) / max(sum(r['ref_chars'] for r in done.values()), 1)
                                    print(
                                        f'[SAP_FULL_S2] {len(done)}/{total_target} (+{n_new}, {n_new/dt:.2f} utt/s, {dt:.0f}s) | '
                                        f'Beam0_CER={b0_c:.4f} S2_CER={s2_c:.4f}',
                                        flush=True,
                                    )
                        if args.limit is not None and len(done) >= args.limit:
                            break
                if args.limit is not None and len(done) >= args.limit:
                    break
        finally:
            f_out.close()

    res = summarize(list(done.values()), head_names)
    summary_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'=== SAP_FULL_S2_DONE in {time.monotonic()-t0:.1f}s ===', flush=True)
    print(json.dumps(res['overall'], indent=2), flush=True)


if __name__ == '__main__':
    main()
