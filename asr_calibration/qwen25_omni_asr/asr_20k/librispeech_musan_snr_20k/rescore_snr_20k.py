"""Fast bit-exact re-scoring of LibriSpeech test-clean + MUSAN additive noise (clean, 20, 10, 0, -10 dB)
using the 20,000-utterance Stage-2 ASR head (asr_exp_20k/runs_s2_from_best/best.pt).
Reuses exact saved greedy transcripts & mean_token_probability from librispeech_musan_snr_20261209.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

ROOT = Path('/path/to/workspace')
OLD_DIR = ROOT / 'audio_calibration_final/asr_exp/librispeech_musan_snr_20261209'
OUT_DIR = ROOT / 'audio_calibration_final/asr_exp_20k/librispeech_musan_snr_20k'
MODEL = ROOT / 'models/Qwen2.5-Omni-3B'
DEVICE = 'cuda:0'
SR = 16000
MAX_TOKENS = 128

sys.path.insert(0, str(ROOT / 'ASR_prompt_only_code'))
sys.path.insert(0, str(ROOT / 'audio_calibration_final/asr_exp'))
from extract_asr import PROMPTS
from head_asr_text_ctx import AttentionAudioHead
from model import compute_binary_metrics

CONDITIONS = [
    ('clean', None, OLD_DIR / 'results/predictions.jsonl'),
    ('mild', 20, OLD_DIR / 'results/predictions.jsonl'),
    ('moderate', 10, OLD_DIR / 'results/predictions.jsonl'),
    ('extreme', 0, OLD_DIR / 'results/predictions.jsonl'),
    ('minus10', -10, OLD_DIR / 'results_negative/predictions.jsonl'),
]

HEAD_CKPTS = {
    'head_20k_s2_best': ROOT / 'audio_calibration_final/asr_exp_20k/runs_s2_from_best/best.pt',
    'head_20k_s2_last': ROOT / 'audio_calibration_final/asr_exp_20k/runs_s2_from_last/best.pt',
    'head_20k_s1_best': ROOT / 'audio_calibration_final/asr_exp_20k/runs_s1/best.pt',
    'head_4k_s2_check': ROOT / 'audio_calibration_final/asr_exp/runs_s2_bcebrier/best.pt',
}


def read_waveform(path):
    audio, sr = sf.read(path, dtype='float32')
    if sr != SR or audio.ndim != 1 or not audio.size:
        raise ValueError(f'Bad audio: {path}')
    return audio


def waveform_power(audio):
    return float(np.mean(np.square(audio, dtype=np.float64)))


def mix(audio, noise, snr_db):
    if snr_db is None:
        return audio
    speech_power = waveform_power(audio)
    noise_power = waveform_power(noise)
    scale = math.sqrt(speech_power / noise_power) * 10 ** (-snr_db / 20)
    added = np.asarray(noise * scale, dtype=np.float32)
    mixed = audio + added
    peak = float(np.max(np.abs(mixed)))
    gain = min(1.0, 0.999 / max(peak, 1e-12))
    return mixed * gain


def main():
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # Load manifest (audio paths)
    manifest = {
        r['id']: r
        for r in (json.loads(l) for l in (OLD_DIR / 'data/test-clean.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())
    }
    noise = read_waveform(OLD_DIR / 'data/noise-free-sound-0030.wav')
    noise = (noise - noise.mean(dtype=np.float64)).astype(np.float32)

    # Load saved predictions per condition
    preds_by_cond = {}
    loaded_files = {}
    for cname, snr, pfile in CONDITIONS:
        if pfile not in loaded_files:
            loaded_files[pfile] = [json.loads(l) for l in pfile.read_text(encoding='utf-8').splitlines() if l.strip()]
        crows = [r for r in loaded_files[pfile] if r['condition'] == cname]
        crows.sort(key=lambda r: (manifest[r['id']]['duration_seconds'], r['id']))
        assert len(crows) == 2620, f'{cname}: expected 2620, got {len(crows)}'
        preds_by_cond[cname] = crows
    print(f'Loaded {len(CONDITIONS)} conditions x 2620 utterances ({time.monotonic()-t0:.1f}s)', flush=True)

    # Load backbone
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map=DEVICE,
        attn_implementation='sdpa', enable_audio_output=False, local_files_only=True,
    ).eval().requires_grad_(False)
    model.disable_talker()
    thinker = model.thinker
    proc = Qwen2_5OmniProcessor.from_pretrained(MODEL, local_files_only=True)
    tok = proc.tokenizer
    tok.padding_side = 'left'
    eos = thinker.generation_config.eos_token_id
    eos0 = eos if isinstance(eos, int) else eos[0]
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    audio_end = tok.convert_tokens_to_ids('<|audio_eos|>')
    audio_token = thinker.config.audio_token_index
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos0

    prompt_str = proc.apply_chat_template(
        [{'role': 'user', 'content': [{'type': 'audio', 'audio': 'input.wav'}, {'type': 'text', 'text': PROMPTS['gigaspeech']}]}],
        add_generation_prompt=True, tokenize=False,
    )
    while isinstance(prompt_str, list) and len(prompt_str) == 1:
        prompt_str = prompt_str[0]

    # Load all heads
    heads = {}
    for hname, hpath in HEAD_CKPTS.items():
        h = AttentionAudioHead(num_heads=4, attention_dropout=0.2).to(DEVICE).eval()
        sd = torch.load(hpath, map_location='cpu', weights_only=False)['state_dict']
        h.load_state_dict(sd, strict=True)
        heads[hname] = h
        print(f'Loaded {hname} <- {hpath}', flush=True)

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
    def encode_hyps(hyps):
        seqs = [torch.tensor(tok.encode(t, add_special_tokens=False)[:MAX_TOKENS] + [im_end], dtype=torch.long, device=DEVICE) for t in hyps]
        ids = pad_sequence(seqs, batch_first=True, padding_value=pad_id)
        last = torch.tensor([len(s) - 1 for s in seqs], device=DEVICE)
        mask = (torch.arange(ids.shape[1], device=DEVICE)[None, :] <= last[:, None]).to(torch.long)
        st = thinker.model(attention_mask=mask, inputs_embeds=thinker.get_input_embeddings()(ids), use_cache=False, return_dict=True).last_hidden_state
        return F.normalize(st[torch.arange(len(seqs), device=DEVICE), last, :].float(), dim=-1)

    # Pre-encode all unique predictions across all 5 conditions once
    uniq_hyps = sorted({r['prediction'] for crows in preds_by_cond.values() for r in crows})
    print(f'Encoding {len(uniq_hyps)} unique predictions...', flush=True)
    hyp_embs = {}
    for i in range(0, len(uniq_hyps), 64):
        bt = uniq_hyps[i:i + 64]
        vecs = encode_hyps(bt).half().cpu()
        for t, v in zip(bt, vecs):
            hyp_embs[t] = v
    print(f'Encoded all unique predictions ({time.monotonic()-t0:.1f}s)', flush=True)

    # Preload all 2,620 clean wavs in RAM (~1 GB) for instant mixing
    clean_wavs = {rid: read_waveform(m['audio']) for rid, m in manifest.items()}
    print(f'Loaded {len(clean_wavs)} clean wavs ({time.monotonic()-t0:.1f}s)', flush=True)

    bs = 32
    summary = {}
    with torch.inference_mode():
        for cname, snr, _ in CONDITIONS:
            tc = time.monotonic()
            crows = preds_by_cond[cname]
            scores_by_head = {hn: [] for hn in heads}
            diffs_4k = []

            for off in range(0, len(crows), bs):
                batch = crows[off:off + bs]
                mix_audio = [mix(clean_wavs[r['id']], noise[:len(clean_wavs[r['id']])], snr) for r in batch]
                raw = proc(text=[prompt_str] * len(batch), audio=mix_audio, return_tensors='pt', padding=True, use_audio_in_video=False).to(DEVICE)
                inputs = {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in raw.items()}
                input_ids = inputs['input_ids']
                starts = [int((ids == audio_end).nonzero()[-1].item()) + 1 for ids in input_ids]
                audio_lengths = (input_ids == audio_token).sum(dim=1).tolist()

                capture.clear()
                capture['active'] = True
                capture['starts'] = starts
                thinker.rope_deltas = None
                _ = thinker(**inputs, use_cache=False, return_dict=True)
                capture['active'] = False

                audio_feats = capture['audio'].split(audio_lengths, dim=0)
                prompt_feats = capture['prompt_hidden']
                ea = pad_sequence(audio_feats, batch_first=True).float()
                ph = pad_sequence(prompt_feats, batch_first=True).float()
                amask = torch.arange(ea.shape[1], device=DEVICE)[None, :] < torch.tensor(audio_lengths, device=DEVICE)[:, None]
                pmask = torch.arange(ph.shape[1], device=DEVICE)[None, :] < torch.tensor([p.shape[0] for p in prompt_feats], device=DEVICE)[:, None]
                mean_logp = torch.tensor([math.log(max(float(r['mean_token_probability']), 1e-30)) for r in batch], dtype=torch.float32, device=DEVICE)
                t_emb = torch.stack([hyp_embs[r['prediction']].float() for r in batch], dim=0).to(DEVICE)

                for hn, hmod in heads.items():
                    probs = hmod(mean_logp, ea, amask, ph, pmask, transcript_emb=t_emb, sequential=True).sigmoid().view(-1).cpu().tolist()
                    scores_by_head[hn].extend(probs)
                    if hn == 'head_4k_s2_check':
                        for p_new, r in zip(probs, batch):
                            diffs_4k.append(abs(p_new - float(r['head'])))

            ys = [int(r['correct']) for r in crows]
            wer = sum(r['word_edits'] for r in crows) / sum(r['ref_words'] for r in crows)
            cond_res = {
                'snr_db': snr,
                'n': len(crows),
                'wer': round(wer, 4),
                'exact_match': round(sum(ys) / len(ys), 4),
                'max_diff_vs_saved_4k': round(max(diffs_4k), 6),
                'mean_diff_vs_saved_4k': round(sum(diffs_4k) / len(diffs_4k), 6),
                'ftp': compute_binary_metrics(ys, [float(r['ftp']) for r in crows]),
                'mean_token_probability': compute_binary_metrics(ys, [float(r['mean_token_probability']) for r in crows]),
                'head_4k_saved': compute_binary_metrics(ys, [float(r['head']) for r in crows]),
            }
            for hn in heads:
                cond_res[hn] = compute_binary_metrics(ys, scores_by_head[hn])
            summary[cname] = cond_res
            m20 = cond_res['head_20k_s2_best']
            print(
                f'[{cname} snr={snr}] ({time.monotonic()-tc:.1f}s) WER={wer:.4f} EM={cond_res["exact_match"]:.4f} '
                f'sanity_4k_max_diff={cond_res["max_diff_vs_saved_4k"]:.6f} | '
                f'20k_s2_best: AUROC={m20["auroc"]:.4f} Acc={m20["accuracy"]:.4f} ECE={m20["ece_10_bins"]:.4f} Brier={m20["brier"]:.4f}',
                flush=True,
            )

    (OUT_DIR / 'summary_20k.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'ALL_RESCORE_20K_DONE in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
