"""4-beam ASR Reranking CER & WER evaluation on stratified SAP Dev (n=500, 61 speakers, 5 etiologies)
for Qwen2.5-Omni-3B, AF3, and SALMONN-2-8B."""
import argparse
import io
import json
import random
import re
import sys
import tarfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, '/path/to/workspace/ASR_prompt_only_code')
sys.path.insert(0, '/path/to/workspace/audio_calibration_final/asr_exp')
sys.path.insert(0, '/path/to/workspace/audio_calibration_final/asr_exp_20k')
sys.path.insert(0, '/path/to/workspace/audio_calibration_final/asr_exp_multi')
sys.path.insert(0, '/path/to/workspace/uncertainty2026')

from model import asr_edit_stats

SAP_INDEX = Path('/path/to/workspace/datasets/SAP/sap_dev_index.json')
OUT_DIR = Path('/path/to/workspace/audio_calibration_final/asr_rerank_exp')
WAV_DIR = OUT_DIR / 'sap500_wavs'
MANIFEST_PATH = OUT_DIR / 'sap500_manifest.json'

MODEL_CFG = {
    'qwen': {
        'exp_dir': Path('/path/to/workspace/audio_calibration_final/asr_exp_20k'),
        'hidden_dim': 2048,
        'audio_dim': 2048,
    },
    'af3': {
        'exp_dir': Path('/path/to/workspace/audio_calibration_final/asr_exp_af3'),
        'hidden_dim': 3584,
        'audio_dim': 3584,
    },
    'salmonn2': {
        'exp_dir': Path('/path/to/workspace/audio_calibration_final/asr_exp_salmonn2'),
        'hidden_dim': 4096,
        'audio_dim': 4096,
    },
}


def norm_en_chars(text: str) -> str:
    # Remove SAP disfluency parentheses like (s-) or keep text normalized for fair CER
    t = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    return t


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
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
    ed = levenshtein(r, h)
    rlen = max(len(r), 1)
    return ed, len(r), ed / rlen


def prepare_sap500():
    if MANIFEST_PATH.exists():
        rows = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
        if len(rows) == 500 and all(Path(r['audio']).exists() for r in rows):
            return rows

    WAV_DIR.mkdir(parents=True, exist_ok=True)
    speakers = json.loads(SAP_INDEX.read_text(encoding='utf-8'))
    rng = random.Random(42)

    # Stratified proportional sampling across all 61 speakers -> exact 500 utterances
    total_utts = sum(len(s['utterances']) for s in speakers)
    picked_by_spk = {}
    quotas = []
    for idx, s in enumerate(speakers):
        valid = [u for u in s['utterances'] if u.get('text', '').strip()]
        exact = 500.0 * len(valid) / max(total_utts, 1)
        q = int(exact)
        quotas.append((idx, q, exact - q, valid))
    rem = 500 - sum(x[1] for x in quotas)
    quotas.sort(key=lambda x: x[2], reverse=True)
    final_q = {x[0]: x[1] + (1 if rank < rem else 0) for rank, x in enumerate(quotas)}

    todo_map = {}
    for idx, s in enumerate(speakers):
        valid = [u for u in s['utterances'] if u.get('text', '').strip()]
        k = min(final_q[idx], len(valid))
        chosen = rng.sample(valid, k)
        picked_by_spk[s['inner_tar']] = {u['filename']: (s['speaker_id'], s['etiology'], u['text']) for u in chosen}
        for u in chosen:
            todo_map[u['filename']] = (s['speaker_id'], s['etiology'], u['text'])

    by_outer = {}
    for s in speakers:
        if picked_by_spk.get(s['inner_tar']):
            by_outer.setdefault(s['outer_tar'], []).append(s)

    rows = []
    for outer_tar_path, spk_list in by_outer.items():
        needed = {s['inner_tar']: picked_by_spk[s['inner_tar']] for s in spk_list}
        with tarfile.open(outer_tar_path, 'r') as outer_tf:
            for member in outer_tf:
                if member.name not in needed:
                    continue
                utt_dict = needed[member.name]
                inner_f = outer_tf.extractfile(member)
                if inner_f is None:
                    continue
                with tarfile.open(fileobj=inner_f, mode='r:*') as inner_tf:
                    for wm in inner_tf:
                        fname = Path(wm.name).name
                        if fname not in utt_dict:
                            continue
                        out_wav = WAV_DIR / fname
                        if not out_wav.exists():
                            wf = inner_tf.extractfile(wm)
                            if wf is None:
                                continue
                            out_wav.write_bytes(wf.read())
                        spk_id, et, txt = utt_dict[fname]
                        rows.append({
                            'id': fname,
                            'task': 'gigaspeech',
                            'audio': str(out_wav),
                            'text': txt,
                            'speaker_id': spk_id,
                            'etiology': et,
                        })

    rows.sort(key=lambda r: r['id'])
    MANIFEST_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[SAP500] Prepared {len(rows)} wavs in {WAV_DIR}', flush=True)
    return rows


def encode_texts(model_name: str, extractor, texts: list[str]) -> dict[str, torch.Tensor]:
    if model_name == 'qwen':
        tok = extractor.processor.tokenizer
        eos_id = int(tok.convert_tokens_to_ids('<|im_end|>'))
        emb_layer = extractor.thinker.get_input_embeddings()
        text_model = extractor.thinker.model
    elif model_name == 'af3':
        tok = extractor.tok
        eos_id = int(extractor.eos0)
        emb_layer = extractor.llm.get_input_embeddings()
        text_model = extractor.llm.model
    else:
        tok = extractor.tok
        eos_id = int(tok.convert_tokens_to_ids('<|im_end|>'))
        emb_layer = extractor.llm.get_input_embeddings()
        text_model = extractor.llm.model

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)
    dev = next(text_model.parameters()).device
    embs = {}
    bs = 64
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            bt = texts[i:i + bs]
            seqs = [tok.encode(t, add_special_tokens=False)[:128] + [eos_id] for t in bt]
            max_len = max(len(s) for s in seqs)
            ids_b = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=dev)
            mask_b = torch.zeros((len(seqs), max_len), dtype=torch.long, device=dev)
            lpos = []
            for j, s in enumerate(seqs):
                ids_b[j, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                mask_b[j, :len(s)] = 1
                lpos.append(len(s) - 1)
            out = text_model(attention_mask=mask_b, inputs_embeds=emb_layer(ids_b), use_cache=False, return_dict=True)
            idx = torch.tensor(lpos, dtype=torch.long, device=dev)
            lh = out[0][torch.arange(len(seqs), device=dev), idx, :].float()
            normed = F.normalize(lh, dim=-1).half().cpu()
            for t, vec in zip(bt, normed):
                embs[t] = vec
    return embs


def load_heads(model_name: str, device: str) -> dict[str, torch.nn.Module]:
    cfg = MODEL_CFG[model_name]
    exp_dir = cfg['exp_dir']
    if model_name == 'qwen':
        from head_asr_text_ctx import AttentionAudioHead
        def mk():
            return AttentionAudioHead(num_heads=4, attention_dropout=0.2)
    else:
        from head_asr_dim import AttentionAudioHead
        def mk():
            return AttentionAudioHead(hidden_dim=cfg['hidden_dim'], audio_dim=cfg['audio_dim'], num_heads=4, attention_dropout=0.2)

    heads = {}
    for name, rel in [
        ('s1_best', 'runs_s1/best.pt'),
        ('s1_last', 'runs_s1/last.pt'),
        ('s2_from_best', 'runs_s2_from_best/best.pt'),
        ('s2_from_last', 'runs_s2_from_last/best.pt'),
    ]:
        p = exp_dir / rel
        if p.exists():
            h = mk().to(device)
            sd = torch.load(p, map_location='cpu', weights_only=False)['state_dict']
            h.load_state_dict(sd)
            h.eval()
            heads[name] = h
    return heads


def eval_strategy(records: list[dict], pick_fn) -> dict:
    tot_w_ed, tot_w_ref = 0, 0
    tot_c_ed, tot_c_ref = 0, 0
    em = 0
    for r in records:
        i = pick_fn(r)
        tot_w_ed += r['edits'][i]
        tot_w_ref += r['ref_len']
        if r['error_rates'][i] == 0.0:
            em += 1
        ced, crl, _ = r['char_stats'][i]
        tot_c_ed += ced
        tot_c_ref += crl
    return {
        'n': len(records),
        'cer_micro': round(tot_c_ed / max(tot_c_ref, 1), 4),
        'wer_micro': round(tot_w_ed / max(tot_w_ref, 1), 4),
        'exact_match': round(em / max(len(records), 1), 4),
        'tot_char_edits': int(tot_c_ed),
        'tot_ref_chars': int(tot_c_ref),
        'tot_word_edits': int(tot_w_ed),
        'tot_ref_words': int(tot_w_ref),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['qwen', 'af3', 'salmonn2'], required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    rows = prepare_sap500()
    print(f'[{args.model}] Loaded {len(rows)} SAP500 utterances', flush=True)

    cache_pt = OUT_DIR / f'sap500_4beam_{args.model}.pt'
    if cache_pt.exists():
        print(f'[{args.model}] Loading existing cache {cache_pt}', flush=True)
        bundle = torch.load(cache_pt, map_location='cpu', weights_only=False)
        records = bundle['records']
        embs = bundle['embs']
    else:
        if args.model == 'qwen':
            from extract_20k import CompactExtractor
            extractor = CompactExtractor('/path/to/workspace/models/Qwen2.5-Omni-3B')
        elif args.model == 'af3':
            import extract_asr_multi, librosa as _lb
            _orig_load = _lb.load
            extract_asr_multi.librosa.load = lambda path, *a, **kw: _orig_load(path, *a, duration=29.5, **kw)
            extractor = extract_asr_multi.AF3FeatureExtractor()
        else:
            from extract_asr_multi import Salmonn2FeatureExtractor
            extractor = Salmonn2FeatureExtractor()

        records = []
        for idx, row in enumerate(rows, 1):
            rec = extractor.extract_one(row)
            rec['char_stats'] = [char_edit_stats(row['text'], c) for c in rec['candidates']]
            records.append(rec)
            if idx % 50 == 0 or idx == len(rows):
                dt = max(time.monotonic() - t0, 1e-6)
                print(f'[{args.model}] Extracted {idx}/{len(rows)} ({idx/dt:.2f} utt/s, {dt:.0f}s)', flush=True)

        uniq_txt = sorted({str(c) for r in records for c in r['candidates']})
        print(f'[{args.model}] Encoding {len(uniq_txt)} unique beam transcripts...', flush=True)
        embs = encode_texts(args.model, extractor, uniq_txt)
        torch.save({'records': records, 'embs': embs}, cache_pt)
        del extractor
        torch.cuda.empty_cache()

    for r in records:
        if 'char_stats' not in r:
            r['char_stats'] = [char_edit_stats(r['reference'], c) for c in r['candidates']]

    device = 'cuda'
    heads = load_heads(args.model, device)
    with torch.inference_mode():
        for r in records:
            K = len(r['candidates'])
            h_p = r['h_prompt'].float().unsqueeze(0).expand(K, -1, -1).to(device)
            e_a = r['e'].float()
            if e_a.ndim == 2:
                e_a = e_a.unsqueeze(0)
            e_a = e_a.expand(K, -1, -1).to(device)
            pmask = torch.ones(h_p.shape[:2], dtype=torch.bool, device=device)
            amask = torch.ones(e_a.shape[:2], dtype=torch.bool, device=device)
            ml = torch.tensor(r['lm_mean_logp'], dtype=torch.float32, device=device)
            t_emb = torch.stack([embs[str(c)].float() for c in r['candidates']], dim=0).to(device)
            r['head_probs'] = {}
            for hname, h in heads.items():
                probs = torch.sigmoid(h(ml, e_a, amask, h_p, pmask, transcript_emb=t_emb, sequential=True))
                r['head_probs'][hname] = [float(x) for x in probs.cpu().tolist()]

    res = {
        'model': args.model,
        'dataset': 'SAP_Dev_strat500',
        'n': len(records),
        'n_with_beam_contrast': sum(1 for r in records if r['has_contrast']),
        'beam0_top1': eval_strategy(records, lambda r: 0),
        'mean_logp_top1': eval_strategy(records, lambda r: int(max(range(len(r['lm_mean_logp'])), key=lambda i: r['lm_mean_logp'][i]))),
        'oracle_best_of_4_wer': eval_strategy(records, lambda r: int(r['best_idx'])),
        'oracle_best_of_4_cer': eval_strategy(records, lambda r: int(min(range(len(r['char_stats'])), key=lambda i: (r['char_stats'][i][0], i)))),
    }
    for hname in heads:
        res[f'rerank_{hname}'] = eval_strategy(records, lambda r, hn=hname: int(max(range(len(r['head_probs'][hn])), key=lambda i: r['head_probs'][hn][i])))

    out_json = OUT_DIR / f'sap500_rerank_{args.model}.json'
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'=== DONE {args.model} ({time.monotonic()-t0:.1f}s) ===', flush=True)
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
