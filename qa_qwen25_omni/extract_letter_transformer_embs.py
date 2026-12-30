"""Extract independent WAVE-style Text Transformer embeddings for option letters A..H.

For each letter c in "ABCDEFGH":
    f"{c}<|im_end|>" -> Qwen2.5-Omni thinker.model (Text Transformer) -> last token hidden state -> L2 normalize -> e_c

Each option letter is encoded independently (no other options, no audio, no question text).
Output shape: [9, 2048] float32 (rows 0..7 = e_A..e_H, row 8 = zeros for unmatched).
"""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

LETTERS = "ABCDEFGH"
HIDDEN_DIM = 2048


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=device,
        attn_implementation="sdpa",
        enable_audio_output=False,
        local_files_only=True,
    ).eval().requires_grad_(False)
    model.disable_talker()
    thinker = model.thinker
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model, local_files_only=True)
    tok = processor.tokenizer

    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    assert im_end_id is not None and im_end_id >= 0, f"Invalid <|im_end|> token id: {im_end_id}"

    seqs = []
    for ch in LETTERS:
        tids = tok.encode(ch, add_special_tokens=False)
        assert len(tids) == 1, f"Expected single token for {ch!r}, got {tids}"
        seqs.append([tids[0], im_end_id])

    input_ids = torch.tensor(seqs, device=device, dtype=torch.long)  # [8, 2]
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    with torch.inference_mode():
        inputs_embeds = thinker.get_input_embeddings()(input_ids)
        outputs = thinker.model(
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            return_dict=True,
        )
        # Last token hidden state at <|im_end|>, L2 normalized (WAVE L2888-2889)
        raw_last = outputs[0][:, -1, :].float()
        normed = F.normalize(raw_last, dim=-1).cpu()

    assert normed.shape == (len(LETTERS), HIDDEN_DIM) and torch.isfinite(normed).all()
    letter_embs = torch.zeros((len(LETTERS) + 1, HIDDEN_DIM), dtype=torch.float32)
    letter_embs[: len(LETTERS)] = normed

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(letter_embs, args.out)

    cos = normed @ normed.T
    print(f"SAVED_LETTER_TRANSFORMER_EMBS: {args.out} shape={tuple(letter_embs.shape)}", flush=True)
    print(f"token_seqs={seqs} im_end_id={im_end_id}", flush=True)
    print("pairwise_cosine (A..D):\n", cos[:4, :4].round(decimals=4), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
