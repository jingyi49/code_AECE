"""4-beam ASR Reranking CER evaluation on asd460 (n=460) for Qwen2.5-Omni-3B, AF3, and SALMONN-2-8B."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, '/path/to/workspace/ASR_prompt_only_code')
sys.path.insert(0, '/path/to/workspace/audio_calibration_final/asr_exp')
sys.path.insert(0, '/path/to/workspace/audio_calibration_final/asr_exp_20k')
sys.path.insert(0, '/path/to/workspace/audio_calibration_final/asr_exp_multi')
sys.path.insert(0, '/path/to/workspace/uncertainty2026')

ASD_ROOT = Path('/path/to/workspace/datasets/asd460')
OUT_DIR = Path('/path/to/workspace/audio_calibration_final/asr_rerank_exp')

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


def load_asd460():
    rows = []
    for line in (ASD_ROOT / 'manifest.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append({
            'id': r['utterance_id'],
            'task': 'wenetspeech',
            'audio': str(ASD_ROOT / r['audio']),
            'text': r['text'],
        })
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
    tot_edits = 0
    tot_ref = 0
    em = 0
    macro_cers = []
    for r in records:
        i = pick_fn(r)
        ed = r['edits'][i]
        rl = r['ref_len']
        tot_edits += ed
        tot_ref += rl
        if r['error_rates'][i] == 0.0:
            em += 1
        macro_cers.append(r['error_rates'][i])
    return {
        'n': len(records),
        'cer_micro': round(tot_edits / max(tot_ref, 1), 4),
        'cer_macro': round(sum(macro_cers) / max(len(macro_cers), 1), 4),
        'exact_match': round(em / max(len(records), 1), 4),
        'tot_edits': int(tot_edits),
        'tot_ref_chars': int(tot_ref),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['qwen', 'af3', 'salmonn2'], required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    rows = load_asd460()
    print(f'[{args.model}] Loaded {len(rows)} asd460 utterances', flush=True)

    cache_pt = OUT_DIR / f'asd460_4beam_{args.model}.pt'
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
            from extract_asr_multi import AF3FeatureExtractor
            extractor = AF3FeatureExtractor()
        else:
            from extract_asr_multi import Salmonn2FeatureExtractor
            extractor = Salmonn2FeatureExtractor()

        records = []
        for idx, row in enumerate(rows, 1):
            rec = extractor.extract_one(row)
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
        'dataset': 'asd460',
        'n': len(records),
        'n_with_beam_contrast': sum(1 for r in records if r['has_contrast']),
        'beam0_top1': eval_strategy(records, lambda r: 0),
        'mean_logp_top1': eval_strategy(records, lambda r: int(max(range(len(r['lm_mean_logp'])), key=lambda i: r['lm_mean_logp'][i]))),
        'oracle_best_of_4': eval_strategy(records, lambda r: int(r['best_idx'])),
    }
    for hname in heads:
        res[f'rerank_{hname}'] = eval_strategy(records, lambda r, hn=hname: int(max(range(len(r['head_probs'][hn])), key=lambda i: r['head_probs'][hn][i])))

    out_json = OUT_DIR / f'asd460_rerank_{args.model}.json'
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'=== DONE {args.model} ({time.monotonic()-t0:.1f}s) ===', flush=True)
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
