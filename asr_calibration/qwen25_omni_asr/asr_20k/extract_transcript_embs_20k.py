"""Extract independent Qwen2.5-Omni Text-Transformer transcript embeddings for 20k train + val + test."""
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

sys.path.insert(0, '/path/to/workspace/ASR_prompt_only_code')
from model import read_rows

MODEL_PATH = '/path/to/workspace/models/Qwen2.5-Omni-3B'
OLD_CACHE = Path('/path/to/workspace/ASR_prompt_only_code/cache_post_audio_eos')
NEW_CACHE = Path('/path/to/workspace/audio_calibration_final/asr_exp_20k/cache')
PREV_EMBS = Path('/path/to/workspace/audio_calibration_final/asr_exp/asr_transcript_embs.pt')
OUT_PATH = Path('/path/to/workspace/audio_calibration_final/asr_exp_20k/asr_transcript_embs_20k.pt')


def main():
    t0 = time.monotonic()
    embs = torch.load(PREV_EMBS, map_location='cpu', weights_only=False) if PREV_EMBS.exists() else {}
    unique_texts = set()
    for task in ('gigaspeech', 'wenetspeech'):
        for r in read_rows(NEW_CACHE / task / 'train'):
            for c in r['candidates']:
                unique_texts.add(str(c))
        for split in ('val', 'test'):
            for r in read_rows(OLD_CACHE / task / split):
                for c in r['candidates']:
                    unique_texts.add(str(c))

    todo = sorted(t for t in unique_texts if t not in embs)
    print(f'Total unique transcripts={len(unique_texts)}, reused={len(unique_texts)-len(todo)}, todo={len(todo)}', flush=True)

    if todo:
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            MODEL_PATH, dtype=torch.bfloat16, device_map='cuda:0',
            attn_implementation='sdpa', enable_audio_output=False, local_files_only=True,
        ).eval().requires_grad_(False)
        model.disable_talker()
        thinker = model.thinker
        processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
        tok = processor.tokenizer
        im_end_id = int(tok.convert_tokens_to_ids('<|im_end|>'))
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else im_end_id)

        bs = 64
        with torch.inference_mode():
            for i in range(0, len(todo), bs):
                batch_txt = todo[i : i + bs]
                seqs = [tok.encode(t, add_special_tokens=False)[:128] + [im_end_id] for t in batch_txt]
                max_len = max(len(s) for s in seqs)
                input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device='cuda')
                attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device='cuda')
                last_pos = []
                for j, s in enumerate(seqs):
                    input_ids[j, : len(s)] = torch.tensor(s, dtype=torch.long, device='cuda')
                    attn_mask[j, : len(s)] = 1
                    last_pos.append(len(s) - 1)
                inputs_embeds = thinker.get_input_embeddings()(input_ids)
                out = thinker.model(attention_mask=attn_mask, inputs_embeds=inputs_embeds, use_cache=False, return_dict=True)
                idx = torch.tensor(last_pos, dtype=torch.long, device='cuda')
                last_h = out[0][torch.arange(len(seqs), device='cuda'), idx, :].float()
                normed = F.normalize(last_h, dim=-1).half().cpu()
                for t, vec in zip(batch_txt, normed):
                    embs[t] = vec
                if (i + bs) % 4096 == 0 or (i + bs) >= len(todo):
                    print(f'Encoded {min(i+bs, len(todo))}/{len(todo)} ({time.monotonic()-t0:.1f}s)', flush=True)

    # Keep only needed keys to stay compact
    final_embs = {t: embs[t] for t in unique_texts}
    torch.save(final_embs, OUT_PATH)
    print(f'SAVED_20K_TRANSCRIPT_EMBS: {OUT_PATH} ({len(final_embs)} entries, {time.monotonic()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
