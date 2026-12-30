"""Extract 4-beam ASR candidates & compact cached features for 10k GigaSpeech-S + 10k WenetSpeech-S.
Reuses existing 4,096 cached rows from ASR_prompt_only_code/cache_post_audio_eos without recomputation,
and extracts the remaining 15,904 utterances with Qwen2.5-Omni-3B (resumable via SQLite BatchCache).
"""
import json
import math
import sys
import time
from pathlib import Path

import librosa
import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

sys.path.insert(0, '/path/to/workspace/ASR_prompt_only_code')
from model import BatchCache, HIDDEN_DIM, asr_edit_stats, read_rows, write_json

MODEL_PATH = '/path/to/workspace/models/Qwen2.5-Omni-3B'
OLD_CACHE_ROOT = Path('/path/to/workspace/ASR_prompt_only_code/cache_post_audio_eos')
EXP_DIR = Path('/path/to/workspace/audio_calibration_final/asr_exp_20k')

PROMPTS = {
    'gigaspeech': 'Transcribe the speech in this audio verbatim in English. Output only the transcription text.',
    'wenetspeech': '请逐字转写这段音频中的中文语音内容，只输出转写文本。',
}


def seed_from_old_cache(task: str, manifest: list[dict], cache: BatchCache) -> int:
    old_dir = OLD_CACHE_ROOT / task / 'train'
    if not (old_dir / 'features.sqlite').exists():
        return 0
    needed = {r['id'] for r in manifest if not cache.contains(r['id'])}
    if not needed:
        return 0
    copied = 0
    for r in read_rows(old_dir):
        if r['id'] in needed:
            cache.put({
                'id': r['id'],
                'task': r['task'],
                'reference': r['reference'],
                'candidates': r['candidates'],
                'h_prompt': r['h_prompt'],
                'e': r['e'],
                'lm_mean_logp': r['lm_mean_logp'],
                'ftp0': float(math.exp(float(r['b'][0][0, 1]))),
                'edits': r['edits'],
                'ref_len': r['ref_len'],
                'error_rates': r['error_rates'],
                'best_idx': r['best_idx'],
                'has_contrast': r['has_contrast'],
                'y': r['y'],
            })
            copied += 1
    cache.flush()
    return copied


class CompactExtractor:
    def __init__(self, model_path: str):
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map='cuda:0',
            attn_implementation='sdpa', enable_audio_output=False, local_files_only=True,
        ).eval().requires_grad_(False)
        self.model.disable_talker()
        self.thinker = self.model.thinker
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_path, local_files_only=True)
        eos = self.thinker.generation_config.eos_token_id
        self.eos_ids = [eos] if isinstance(eos, int) else list(eos)
        self.eos0 = self.eos_ids[0]
        self.audio_eos_id = int(self.processor.tokenizer.convert_tokens_to_ids('<|audio_eos|>'))
        self.state = {}
        self._capture = False
        self.thinker.lm_head.register_forward_pre_hook(self._pre_lm_head)
        self._orig_audio_fn = self.thinker.get_audio_features
        self.thinker.get_audio_features = self._capture_audio

    def _pre_lm_head(self, _m, inputs):
        if not self._capture:
            return None
        hidden = inputs[0][:, self.state['start']:, :]
        self.state['h'] = hidden.detach()
        return (hidden,)

    def _capture_audio(self, *args, **kwargs):
        if not self._capture:
            return self._orig_audio_fn(*args, **kwargs)
        if 'audio' not in self.state:
            self.state['audio'] = self._orig_audio_fn(*args, **kwargs).detach()
        return self.state['audio']

    @torch.inference_mode()
    def extract_one(self, row: dict) -> dict:
        task = row['task']
        wav, _ = librosa.load(row['audio'], sr=16000, mono=True)
        msg = [{'role': 'user', 'content': [{'type': 'audio', 'audio': row['audio']}, {'type': 'text', 'text': PROMPTS[task]}]}]
        text = self.processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
        while isinstance(text, list) and len(text) == 1:
            text = text[0]
        inputs = self.processor(text=[text], audio=[wav], return_tensors='pt', padding=True).to('cuda').to(torch.bfloat16)
        prompt_len = inputs.input_ids.shape[1]
        post_audio_start = int((inputs.input_ids[0] == self.audio_eos_id).nonzero(as_tuple=True)[0][-1].item()) + 1

        # 1. 4-beam generation
        self._capture = False
        self.state.clear()
        self.thinker.rope_deltas = None
        gen_out = self.thinker.generate(
            **inputs, max_new_tokens=128, do_sample=False, num_beams=4, num_return_sequences=4,
            eos_token_id=self.eos_ids, pad_token_id=self.eos0, return_dict_in_generate=True, output_scores=False,
        )
        candidates = []
        for i in range(4):
            trimmed = []
            for tid in gen_out.sequences[i, prompt_len:].tolist():
                if tid in self.eos_ids:
                    break
                trimmed.append(tid)
            candidates.append(self.processor.tokenizer.decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip())

        # 2. Prompt-only forward (captures h_prompt, audio features, and token-0 full-vocab FTP)
        self._capture = True
        self.state.clear()
        self.state['start'] = post_audio_start
        self.thinker.rope_deltas = None
        prompt_out = self.thinker(**inputs, use_cache=False, return_dict=True)
        h_prompt = self.state['h'][0].half().cpu()
        e_audio = self.state['audio'].half().cpu()
        ftp0 = float(math.exp(float(prompt_out.logits[0, -1].float().log_softmax(-1).max().item())))
        del prompt_out

        # 3. Teacher-force 4 candidates for mean token logp
        self.state['start'] = prompt_len - 1
        lm_mean_logp, edits_list, err_list = [], [], []
        ref_len = 0
        for hyp in candidates:
            ids = torch.tensor(self.processor.tokenizer.encode(hyp, add_special_tokens=False) + [self.eos0], device='cuda')
            step_in = dict(inputs)
            step_in['input_ids'] = torch.cat([inputs.input_ids, ids[:-1][None]], dim=1)
            step_in['attention_mask'] = torch.cat([inputs.attention_mask, torch.ones((1, len(ids) - 1), device='cuda', dtype=inputs.attention_mask.dtype)], dim=1)
            self.thinker.rope_deltas = None
            out = self.thinker(**step_in, use_cache=False, return_dict=True)
            lp = out.logits[0].float().log_softmax(-1)
            lm_mean_logp.append(float(lp.gather(1, ids[:, None]).mean().item()))
            edits, rlen, err = asr_edit_stats(row['text'], hyp, task)
            edits_list.append(edits)
            ref_len = rlen
            err_list.append(err)
            del out, lp

        best_idx = int(min(range(4), key=lambda i: (err_list[i], i)))
        return {
            'id': row['id'],
            'task': task,
            'reference': row['text'],
            'candidates': candidates,
            'h_prompt': h_prompt,
            'e': e_audio,
            'lm_mean_logp': lm_mean_logp,
            'ftp0': ftp0,
            'edits': edits_list,
            'ref_len': ref_len,
            'error_rates': err_list,
            'best_idx': best_idx,
            'has_contrast': min(err_list) < max(err_list),
            'y': torch.tensor([float(e == 0.0) for e in err_list], dtype=torch.float32),
        }


def main():
    extractor = None
    for task in ('gigaspeech', 'wenetspeech'):
        manifest = json.loads((EXP_DIR / 'data' / f'{task}.train.json').read_text(encoding='utf-8'))
        out_dir = EXP_DIR / 'cache' / task / 'train'
        if (out_dir / 'complete.json').exists():
            print(f'[{task}] already complete, skipping', flush=True)
            continue
        cache = BatchCache(out_dir, batch_size=32)
        copied = seed_from_old_cache(task, manifest, cache)
        todo = [r for r in manifest if not cache.contains(r['id'])]
        print(f'[{task}] total={len(manifest)} reused_old={copied} already_in_db={len(manifest)-len(todo)-copied} todo={len(todo)}', flush=True)
        if todo and extractor is None:
            extractor = CompactExtractor(MODEL_PATH)
        t0 = time.monotonic()
        for idx, row in enumerate(todo, 1):
            cache.put(extractor.extract_one(row))
            if idx % 200 == 0 or idx == len(todo):
                dt = max(time.monotonic() - t0, 1e-6)
                print(f'EXTRACT_20K {task} {idx}/{len(todo)} ({idx/dt:.2f} utt/s, elapsed={dt:.0f}s)', flush=True)
        cache.close()
        write_json(out_dir / 'complete.json', {'n': len(manifest), 'compact': True})
        print(f'COMPLETE_20K_CACHE {task} n={len(manifest)}', flush=True)


if __name__ == '__main__':
    main()
