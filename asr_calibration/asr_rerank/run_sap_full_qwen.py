"""Full SAP Dev (21,254 utterances, 61 speakers, 5 etiologies) Batched 4-Beam ASR Reranking
for Qwen2.5-Omni-3B + 20k-trained AttentionAudioHead (s1_best, s1_last, s2_from_best, s2_from_last).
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
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

sys.path.insert(0, '/path/to/workspace/ASR_prompt_only_code')
sys.path.insert(0, '/path/to/workspace/audio_calibration_final/asr_exp')
from head_asr_text_ctx import AttentionAudioHead
from model import asr_edit_stats

SAP_INDEX = Path('/path/to/workspace/datasets/SAP/sap_dev_index.json')
EXP_20K = Path('/path/to/workspace/audio_calibration_final/asr_exp_20k')
OUT_DIR = Path('/path/to/workspace/audio_calibration_final/asr_rerank_exp')
MODEL_PATH = '/path/to/workspace/models_past/Qwen2.5-Omni-3B'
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
        p = EXP_20K / rel
        if p.exists():
            h = AttentionAudioHead(num_heads=4, attention_dropout=0.2).to(device).eval()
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

    keys = ['beam0_top1', 'oracle_wer', 'oracle_cer'] + [f'rerank_{hn}' for hn in head_names]
    out = {
        'model': 'Qwen2.5-Omni-3B',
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
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_DIR / 'sap_full_qwen.jsonl'
    summary_path = OUT_DIR / 'sap_full_rerank_qwen.json'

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
    print(f'[SAP_FULL_QWEN] total={total_target}, already_done={len(done)}, todo={max(0, total_target - len(done))}', flush=True)

    heads = load_heads(DEVICE)
    head_names = list(heads.keys())
    print(f'[SAP_FULL_QWEN] Loaded heads: {head_names}', flush=True)

    if len(done) < total_target:
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            MODEL_PATH, dtype=torch.bfloat16, device_map=DEVICE,
            attn_implementation='sdpa', enable_audio_output=False, local_files_only=True,
        ).eval().requires_grad_(False)
        model.disable_talker()
        thinker = model.thinker
        proc = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
        tok = proc.tokenizer
        tok.padding_side = 'left'

        eos_cfg = thinker.generation_config.eos_token_id
        eos_ids = [eos_cfg] if isinstance(eos_cfg, int) else list(eos_cfg)
        eos0 = eos_ids[0]
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos0
        im_end = tok.convert_tokens_to_ids('<|im_end|>')
        audio_end = tok.convert_tokens_to_ids('<|audio_eos|>')
        audio_token = thinker.config.audio_token_index

        prompt_str = proc.apply_chat_template(
            [{'role': 'user', 'content': [{'type': 'audio', 'audio': 'input.wav'}, {'type': 'text', 'text': ASR_PROMPT}]}],
            add_generation_prompt=True, tokenize=False,
        )
        while isinstance(prompt_str, list) and len(prompt_str) == 1:
            prompt_str = prompt_str[0]

        capture = {'active': False}
        orig_audio = thinker.get_audio_features

        def cap_audio(*a, **kw):
            out = orig_audio(*a, **kw)
            if capture['active']:
                capture['audio'] = out.detach()
            return out

        def cap_prompt(_m, ins):
            if capture['active'] and 'prompt_hidden' not in capture:
                h = ins[0]
                capture['prompt_hidden'] = [row[s:].detach() for row, s in zip(h, capture['starts'])]
                return (h[:, -1:, :],)
            return None

        thinker.get_audio_features = cap_audio
        thinker.lm_head.register_forward_pre_hook(cap_prompt)

        @torch.inference_mode()
        def encode_hyps(hyps: list[str]) -> torch.Tensor:
            seqs = [torch.tensor(tok.encode(t, add_special_tokens=False)[:MAX_NEW_TOKENS] + [im_end], dtype=torch.long, device=DEVICE) for t in hyps]
            ids = pad_sequence(seqs, batch_first=True, padding_value=pad_id)
            last = torch.tensor([len(s) - 1 for s in seqs], device=DEVICE)
            mask = (torch.arange(ids.shape[1], device=DEVICE)[None, :] <= last[:, None]).to(torch.long)
            st = thinker.model(attention_mask=mask, inputs_embeds=thinker.get_input_embeddings()(ids), use_cache=False, return_dict=True).last_hidden_state
            return F.normalize(st[torch.arange(len(seqs), device=DEVICE), last, :].float(), dim=-1)

        @torch.inference_mode()
        def process_batch(batch_items: list[dict]) -> list[dict]:
            B = len(batch_items)
            wavs = [it['wav'] for it in batch_items]
            raw = proc(text=[prompt_str] * B, audio=wavs, return_tensors='pt', padding=True, use_audio_in_video=False).to(DEVICE)
            inputs = {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in raw.items()}
            input_ids = inputs['input_ids']
            t_prompt = input_ids.shape[1]
            starts = [int((ids == audio_end).nonzero()[-1].item()) + 1 for ids in input_ids]
            audio_lengths = (input_ids == audio_token).sum(dim=1).tolist()

            # 1. Batched prefill to capture prompt_hidden & audio features
            capture.clear()
            capture['active'] = True
            capture['starts'] = starts
            thinker.rope_deltas = None
            _ = thinker(**inputs, use_cache=False, return_dict=True)
            capture['active'] = False
            audio_feats = capture['audio'].split(audio_lengths, dim=0)
            prompt_feats = capture['prompt_hidden']

            # 2. Batched 4-beam generation
            thinker.rope_deltas = None
            gen_out = thinker.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                num_beams=4, num_return_sequences=4, length_penalty=1.0,
                eos_token_id=eos_ids, pad_token_id=pad_id,
                return_dict_in_generate=True, output_scores=True,
            )
            seqs = gen_out.sequences[:, t_prompt:]  # [B*4, L]
            seq_scores = gen_out.sequences_scores.float()  # [B*4] exact length-norm mean logp

            all_hyps = []
            for row_ids in seqs.tolist():
                trimmed = []
                for tid in row_ids:
                    if tid in eos_ids:
                        break
                    trimmed.append(tid)
                all_hyps.append(tok.decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip())

            # 3. Encode all B*4 beam transcripts in one batch
            t_embs = encode_hyps(all_hyps)  # [B*4, D]

            # 4. Score all 4 beams per utterance with each head
            ea_pad = pad_sequence(audio_feats, batch_first=True).float()  # [B, La, Da]
            ph_pad = pad_sequence(prompt_feats, batch_first=True).float()  # [B, Lp, Dp]
            amask = torch.arange(ea_pad.shape[1], device=DEVICE)[None, :] < torch.tensor(audio_lengths, device=DEVICE)[:, None]
            pmask = torch.arange(ph_pad.shape[1], device=DEVICE)[None, :] < torch.tensor([p.shape[0] for p in prompt_feats], device=DEVICE)[:, None]

            ea_4 = ea_pad.repeat_interleave(4, dim=0)
            ph_4 = ph_pad.repeat_interleave(4, dim=0)
            am_4 = amask.repeat_interleave(4, dim=0)
            pm_4 = pmask.repeat_interleave(4, dim=0)

            probs_by_head = {}
            for hn, hmod in heads.items():
                p4 = hmod(seq_scores, ea_4, am_4, ph_4, pm_4, transcript_emb=t_embs, sequential=True).sigmoid().view(B, 4).cpu().tolist()
                probs_by_head[hn] = p4

            out_recs = []
            for b, it in enumerate(batch_items):
                cands = all_hyps[b * 4:(b + 1) * 4]
                ref = it['text']
                w_stats = [asr_edit_stats(ref, c, 'gigaspeech') for c in cands]
                c_stats = [char_edit_stats(ref, c) for c in cands]
                ref_words = w_stats[0][1]
                ref_chars = c_stats[0][1]

                def pack(i: int):
                    return {'idx': int(i), 'w_ed': int(w_stats[i][0]), 'c_ed': int(c_stats[i][0])}

                best_w = min(range(4), key=lambda i: (w_stats[i][0], i))
                best_c = min(range(4), key=lambda i: (c_stats[i][0], i))
                picks = {
                    'beam0_top1': pack(0),
                    'oracle_wer': pack(best_w),
                    'oracle_cer': pack(best_c),
                }
                for hn in head_names:
                    ps = probs_by_head[hn][b]
                    bi = max(range(4), key=lambda i: ps[i])
                    picks[f'rerank_{hn}'] = pack(bi)

                out_recs.append({
                    'filename': it['filename'],
                    'speaker_id': it['speaker_id'],
                    'etiology': it['etiology'],
                    'ref_words': int(ref_words),
                    'ref_chars': int(ref_chars),
                    'picks': picks,
                })
            return out_recs

        def run_with_oom_fallback(batch_items: list[dict]) -> list[dict]:
            try:
                return process_batch(batch_items)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(batch_items) == 1:
                    raise
                mid = len(batch_items) // 2
                return run_with_oom_fallback(batch_items[:mid]) + run_with_oom_fallback(batch_items[mid:])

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
                        spk_items = []
                        with tarfile.open(fileobj=inner_f, mode='r:*') as inner_tf:
                            for wm in inner_tf:
                                fname = Path(wm.name).name
                                if fname not in utt_map:
                                    continue
                                wf = inner_tf.extractfile(wm)
                                if wf is None:
                                    continue
                                wav = decode_wav_bytes(wf.read())
                                spk_items.append({
                                    'filename': fname,
                                    'speaker_id': spk['speaker_id'],
                                    'etiology': spk['etiology'],
                                    'text': utt_map[fname],
                                    'wav': wav,
                                })
                        # Sort by duration for tight batching
                        spk_items.sort(key=lambda x: len(x['wav']))
                        for off in range(0, len(spk_items), args.batch_size):
                            if args.limit is not None and len(done) >= args.limit:
                                break
                            chunk = spk_items[off:off + args.batch_size]
                            if args.limit is not None:
                                chunk = chunk[:max(0, args.limit - len(done))]
                            recs = run_with_oom_fallback(chunk)
                            for rec in recs:
                                f_out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                                done[rec['filename']] = rec
                                n_new += 1
                            f_out.flush()
                            if n_new % 256 < len(recs) or len(done) >= total_target:
                                dt = max(time.monotonic() - t_eval, 1e-6)
                                b0_c = sum(r['picks']['beam0_top1']['c_ed'] for r in done.values()) / max(sum(r['ref_chars'] for r in done.values()), 1)
                                s2_c = sum(r['picks']['rerank_s2_from_best']['c_ed'] for r in done.values()) / max(sum(r['ref_chars'] for r in done.values()), 1)
                                print(
                                    f'[SAP_FULL_QWEN] {len(done)}/{total_target} (+{n_new}, {n_new/dt:.2f} utt/s, {dt:.0f}s) | '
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
    print(f'=== SAP_FULL_QWEN_DONE in {time.monotonic()-t0:.1f}s ===', flush=True)
    print(json.dumps(res['overall'], indent=2), flush=True)


if __name__ == '__main__':
    main()
