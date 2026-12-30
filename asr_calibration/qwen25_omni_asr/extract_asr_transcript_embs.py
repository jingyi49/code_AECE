"""Extract independent WAVE-style Qwen2.5-Omni Text-Transformer embeddings for all ASR candidate transcripts.
For each transcript s:
    f"{s}<|im_end|>" -> Qwen2.5-Omni thinker.model -> last token (<|im_end|>) hidden state -> L2 normalize -> e_s [2048]
"""
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

sys.path.insert(0, "/path/to/workspace/ASR_prompt_only_code")
from model import read_rows

MODEL_PATH = "/path/to/workspace/models/Qwen2.5-Omni-3B"
CACHE_ROOT = Path("/path/to/workspace/ASR_prompt_only_code/cache_post_audio_eos")
OUT_PATH = Path("/path/to/workspace/audio_calibration_final/asr_exp/asr_transcript_embs.pt")


def main():
    t0 = time.monotonic()
    unique_texts = set()
    for task in ("gigaspeech", "wenetspeech"):
        for split in ("train", "val", "test"):
            for r in read_rows(CACHE_ROOT / task / split):
                for c in r["candidates"]:
                    unique_texts.add(str(c))
    texts = sorted(unique_texts)
    print(f"Found {len(texts)} unique candidate transcripts across 6 splits", flush=True)

    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", enable_audio_output=False, local_files_only=True,
    ).eval().requires_grad_(False)
    model.disable_talker()
    thinker = model.thinker
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
    tok = processor.tokenizer
    im_end_id = int(tok.convert_tokens_to_ids("<|im_end|>"))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else im_end_id)

    embs = {}
    bs = 64
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            batch_txt = texts[i : i + bs]
            seqs = [tok.encode(t, add_special_tokens=False)[:128] + [im_end_id] for t in batch_txt]
            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device="cuda")
            attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device="cuda")
            last_pos = []
            for j, s in enumerate(seqs):
                input_ids[j, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                attn_mask[j, : len(s)] = 1
                last_pos.append(len(s) - 1)
            inputs_embeds = thinker.get_input_embeddings()(input_ids)
            out = thinker.model(attention_mask=attn_mask, inputs_embeds=inputs_embeds, use_cache=False, return_dict=True)
            h = out[0]  # [B, L, 2048]
            idx = torch.tensor(last_pos, dtype=torch.long, device="cuda")
            last_h = h[torch.arange(len(seqs), device="cuda"), idx, :].float()
            normed = F.normalize(last_h, dim=-1).half().cpu()
            for t, vec in zip(batch_txt, normed):
                embs[t] = vec
            if (i + bs) % 2048 == 0 or (i + bs) >= len(texts):
                print(f"Encoded {min(i+bs, len(texts))}/{len(texts)} ({time.monotonic()-t0:.1f}s)", flush=True)

    torch.save(embs, OUT_PATH)
    print(f"SAVED_ASR_TRANSCRIPT_EMBS: {OUT_PATH} ({len(embs)} entries, {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
