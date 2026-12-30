"""Extract frozen Qwen3-Omni features for the shared multiple-choice QA head."""

import argparse
import fcntl
import hashlib
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F

SHARED_SOURCE = Path(os.environ.get(
    "QWEN3_OMNI_SHARED_SOURCE_DIR",
    Path(__file__).resolve().parents[1] / "af3_3dom_qa_20261209",
))
sys.path.insert(0, str(SHARED_SOURCE))
from audio_io import AudioReader
from extract_af3 import DOMAINS, LETTERS, extract_split, match_prediction, prompt_for
from feature_store import compression_module


DEFAULT_MODEL = Path("/path/to/workspace/models/Qwen3-Omni-30B-A3B-Instruct")
FEATURE_DIM = 2048
FEATURE_VERSION = "qwen3-omni-30b-abc-letter-v1"
GREEDY_RECHECK_MARGIN = 0.5


class Extractor:
    def __init__(self, model_path):
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

        print(f"QWEN3_LOAD {model_path}", flush=True)
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(model_path, local_files_only=True)
        model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
            enable_audio_output=False, local_files_only=True,
        ).eval().requires_grad_(False)
        self.thinker = model.thinker
        self.device = self.thinker.get_input_embeddings().weight.device
        self.tokenizer = self.processor.tokenizer
        self.audio_end_id = self.tokenizer.convert_tokens_to_ids("<|audio_end|>")
        self.audio_token_id = self.thinker.config.audio_token_id
        self.eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        eos = self.thinker.generation_config.eos_token_id
        if eos is None:
            eos = self.eos
        self.stop_ids = [eos] if isinstance(eos, int) else list(eos)
        if self.eos not in self.stop_ids:
            self.stop_ids.append(self.eos)
        letter_ids = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
        if any(len(ids) != 1 for ids in letter_ids):
            raise ValueError(f"Expected single-token option letters, found {letter_ids}")
        self.letters = torch.tensor([ids[0] for ids in letter_ids], dtype=torch.long, device=self.device)
        # Only the final prompt position is used for language-model scoring.
        self.thinker.lm_head.register_forward_pre_hook(
            lambda _module, args: (args[0][:, -1:, :],)
        )

    @torch.inference_mode()
    def letter_embeddings(self):
        ids = torch.stack((self.letters, torch.full_like(self.letters, self.eos)), dim=1)
        hidden = self.thinker.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        return F.pad(F.normalize(hidden[:, -1].float().cpu(), dim=-1), (0, 0, 0, 1))

    def prepare_input(self, waveform, row):
        return self.to_device(self.encode_input(waveform, row))

    def encode_input(self, waveform, row):
        conversation = [{"role": "user", "content": [
            {"type": "audio", "audio": "waveform"},
            {"type": "text", "text": prompt_for(row)},
        ]}]
        rendered = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        return self.processor(
            text=[rendered], audio=[waveform], padding=True, padding_side="left",
            return_tensors="pt", use_audio_in_video=False,
        )

    def to_device(self, encoded):
        return {
            key: value.to(self.device, dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
            for key, value in encoded.items()
        }

    def prepare_inputs(self, rows, waveforms):
        # Whisper pads raw waveforms before computing the STFT. Encode each
        # recording independently to preserve its singleton boundary frames.
        samples = [self.encode_input(waveform, row) for row, waveform in zip(rows, waveforms)]

        def padded(key, *, left=False, value=0):
            values = [sample[key] for sample in samples]
            width = max(tensor.shape[-1] for tensor in values)
            batches = []
            for tensor in values:
                extra = width - tensor.shape[-1]
                boundaries = (extra, 0) if left else (0, extra)
                batches.append(F.pad(tensor, boundaries, value=value))
            return torch.cat(batches, dim=0)

        pad_id = self.tokenizer.pad_token_id
        return self.to_device({
            "input_ids": padded("input_ids", left=True, value=self.eos if pad_id is None else pad_id),
            "attention_mask": padded("attention_mask", left=True),
            "input_features": padded("input_features"),
            "feature_attention_mask": padded("feature_attention_mask"),
        })

    @staticmethod
    def answer_indices(row):
        count = len(row["choices"])
        gold = int(row["gold_index"])
        if not 2 <= count <= len(LETTERS) or not 0 <= gold < count:
            raise ValueError(f"Invalid choices or gold_index for {row['id']}")
        gold_indices = row.get("gold_indices", [gold]) if row.get("split") == "test" else [gold]
        if gold not in gold_indices or any(not 0 <= index < count for index in gold_indices):
            raise ValueError(f"Invalid gold_indices for {row['id']}: {gold_indices}")
        return gold, gold_indices

    @staticmethod
    def make_payload(row, gold, gold_indices, prompt_h, acoustic, selected_logp, candidate_logp, raw, ftp):
        choices = row["choices"]
        option = match_prediction(raw, choices)
        if not acoustic.numel() or not all(torch.isfinite(value).all()
                                           for value in (prompt_h, acoustic, selected_logp, candidate_logp)):
            raise ValueError(f"Missing or non-finite Qwen3 features for {row['id']}")
        result = {
            "id": row["id"], "task": row["task"], "question": row["question"], "choices": choices,
            "prompt_h": prompt_h, "prediction_logp": selected_logp,
            "candidate_logp": list(candidate_logp.unbind()), "prediction_index": option,
            "gold_index": gold, "correct": option in gold_indices, "raw_prediction": raw, "ftp": ftp,
        }
        if len(gold_indices) > 1:
            result["gold_indices"] = gold_indices
        if "domain" in row:
            result["domain"] = row["domain"]
        return result, acoustic

    def generate(self, inputs):
        return self.thinker.generate(
            **inputs, max_new_tokens=16, do_sample=False, num_beams=1, use_cache=True,
            pad_token_id=self.eos, eos_token_id=self.stop_ids,
            return_dict_in_generate=True, output_logits=True,
        )

    @torch.inference_mode()
    def extract(self, row, waveform, *, verify=False):
        identifier = row["id"]
        count = len(row["choices"])
        gold, gold_indices = self.answer_indices(row)

        inputs = self.prepare_input(waveform, row)
        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        prompt_length = ids.shape[1]
        audio_end = (ids[0] == self.audio_end_id).nonzero(as_tuple=True)[0]
        if audio_end.numel() != 1 or int(audio_end.item()) + 1 >= prompt_length:
            raise ValueError(f"Expected one audio segment followed by a text prompt for {identifier}")
        text_start = int(audio_end.item()) + 1
        capture = {}

        def capture_prefill(_module, _args, output):
            if "prompt_h" not in capture:
                hidden = output.last_hidden_state
                if hidden.shape[1] != prompt_length:
                    raise ValueError(f"Unexpected prefill shape for {identifier}: {tuple(hidden.shape)}")
                capture["prompt_h"] = hidden[0, text_start:].detach()

        def capture_audio(_module, _args, output):
            capture["audio"] = output.last_hidden_state.detach()

        state_hook = self.thinker.model.register_forward_hook(capture_prefill)
        audio_hook = self.thinker.audio_tower.register_forward_hook(capture_audio)
        try:
            generated = self.generate(inputs)
        finally:
            state_hook.remove()
            audio_hook.remove()

        token_ids = generated.sequences[0, prompt_length:]
        if not token_ids.numel() or len(generated.logits) != token_ids.numel():
            raise ValueError(f"Generation and logits do not align for {identifier}")
        step_logp = F.log_softmax(torch.cat(generated.logits).float(), dim=-1)
        selected_logp = step_logp.gather(1, token_ids[:, None]).squeeze(1)
        raw = self.tokenizer.decode(token_ids.tolist(), skip_special_tokens=True).strip()

        # Reuse Qwen's audio-aware prefill and its saved RoPE offset for every option.
        cache = generated.past_key_values
        if cache is None or cache.get_seq_length() < prompt_length:
            raise ValueError(f"Incomplete prefill cache for {identifier}")
        cache.crop(prompt_length)
        cache.batch_repeat_interleave(count)
        letters = self.letters[:count]
        answer_mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1).expand(count, -1)
        suffix = self.thinker(
            input_ids=letters[:, None], attention_mask=answer_mask, past_key_values=cache,
            cache_position=torch.tensor([prompt_length], device=self.device),
            use_cache=True, return_dict=True,
        )
        terminal_logp = F.log_softmax(suffix.logits[:, 0].float(), dim=-1)[:, self.eos]
        if verify:
            direct = self.thinker(
                **{**inputs, "input_ids": torch.cat((ids, letters[:1].reshape(1, 1)), dim=1),
                   "attention_mask": answer_mask[:1]},
                use_cache=False, return_dict=True,
            )
            direct_logp = F.log_softmax(direct.logits[0, -1].float(), dim=-1)[self.eos]
            torch.testing.assert_close(terminal_logp[0], direct_logp, atol=0.08, rtol=0.0)
            print(f"QWEN3_CACHE_PARITY cached={terminal_logp[0].item():.6f} "
                  f"direct={direct_logp.item():.6f}", flush=True)

        candidate_logp = torch.stack((step_logp[0, letters], terminal_logp), dim=1).half().cpu()
        prompt_h = capture["prompt_h"].half().cpu().contiguous()
        acoustic = capture["audio"].reshape(-1, FEATURE_DIM).half().cpu().contiguous()
        selected_logp = selected_logp.half().cpu()
        return self.make_payload(
            row, gold, gold_indices, prompt_h, acoustic, selected_logp, candidate_logp,
            raw, math.exp(float(step_logp[0].max())),
        )

    @torch.inference_mode()
    def extract_batch(self, rows, waveforms):
        if not rows or len(rows) != len(waveforms):
            raise ValueError("Expected the same nonzero number of questions and waveforms")
        if len(rows) == 1:
            return [self.extract(rows[0], waveforms[0])]
        try:
            results, close_calls = self._extract_batch(rows, waveforms)
        except torch.cuda.OutOfMemoryError:
            print(f"QWEN3_BATCH_OOM questions={len(rows)} retrying_with_smaller_batches", flush=True)
        else:
            # A small BF16 rounding difference can flip a near-tie in greedy decoding.
            for index in close_calls:
                results[index] = self.extract(rows[index], waveforms[index])
            return results
        # Retry outside the exception handler so the failed batch's tensors
        # are released with its traceback before allocating the smaller batch.
        torch.cuda.empty_cache()
        middle = len(rows) // 2
        return (self.extract_batch(rows[:middle], waveforms[:middle])
                + self.extract_batch(rows[middle:], waveforms[middle:]))

    def _extract_batch(self, rows, waveforms):
        gold = [self.answer_indices(row) for row in rows]
        counts = [len(row["choices"]) for row in rows]
        inputs = self.prepare_inputs(rows, waveforms)
        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        batch_size, prompt_length = ids.shape
        ends = ids.eq(self.audio_end_id) & mask.bool()
        audio_sizes = (ids.eq(self.audio_token_id) & mask.bool()).sum(dim=1)
        bounds = torch.stack((ends.sum(dim=1), ends.long().argmax(dim=1) + 1, audio_sizes, mask[:, -1]))
        end_counts, text_starts, audio_lengths, final_mask = bounds.tolist()
        for row, n_ends, text_start, audio_length, valid in zip(
            rows, end_counts, text_starts, audio_lengths, final_mask,
        ):
            if n_ends != 1 or text_start >= prompt_length or not audio_length or not valid:
                raise ValueError(f"Expected one audio segment followed by valid prompt text for {row['id']}")

        # Transformers 4.57.6 passes packed audio lengths only to FA2, so
        # the SDPA tower would otherwise let recordings attend to one another.
        # Encode each recording separately and batch the frozen Thinker.
        acoustics = []
        for index, audio_length in enumerate(audio_lengths):
            audio = self.thinker.get_audio_features(
                inputs["input_features"][index:index + 1],
                feature_attention_mask=inputs["feature_attention_mask"][index:index + 1],
            )
            if audio.shape != (audio_length, FEATURE_DIM):
                raise ValueError(f"Audio embeddings do not match prompt placeholders for {rows[index]['id']}")
            acoustics.append(audio)
        packed_audio = torch.cat(acoustics, dim=0)
        capture = {}

        def capture_prefill(_module, _args, output):
            if "prefill" not in capture:
                capture["prefill"] = output.last_hidden_state.detach()

        state_hook = self.thinker.model.register_forward_hook(capture_prefill)
        try:
            with patch.object(self.thinker, "get_audio_features", new=lambda *_args, **_kwargs: packed_audio):
                generated = self.generate(inputs)
        finally:
            state_hook.remove()

        if capture["prefill"].shape != (batch_size, prompt_length, FEATURE_DIM):
            raise ValueError(f"Unexpected batched prefill shape: {tuple(capture['prefill'].shape)}")
        tokens = generated.sequences[:, prompt_length:]
        if not tokens.shape[1] or len(generated.logits) != tokens.shape[1]:
            raise ValueError("Batched generation and logits do not align")
        logp = F.log_softmax(torch.stack(generated.logits, dim=1).float(), dim=-1)
        selected_logp = logp.gather(2, tokens.unsqueeze(-1)).squeeze(-1).half().cpu()
        ftp = [math.exp(value) for value in logp[:, 0, :].amax(dim=-1).tolist()]

        # The cache keeps the shared padded prefix width for each row,
        # including its left pads.
        owner = torch.tensor(
            [index for index, count in enumerate(counts) for _ in range(count)],
            device=self.device,
        )
        letters = torch.cat([self.letters[:count] for count in counts])
        cache = generated.past_key_values
        if cache is None or cache.get_seq_length() < prompt_length:
            raise ValueError("Incomplete batched prefill cache")
        cache.crop(prompt_length)
        cache.batch_select_indices(owner)
        answer_mask = torch.cat((mask, mask.new_ones((batch_size, 1))), dim=1).index_select(0, owner)
        rope_deltas = self.thinker.rope_deltas
        if rope_deltas is None or rope_deltas.shape != (batch_size, 1):
            raise ValueError("Missing per-question Qwen RoPE offsets")
        suffix_position = (rope_deltas.index_select(0, owner) + prompt_length).unsqueeze(0).expand(3, -1, -1)
        suffix = self.thinker(
            input_ids=letters[:, None], attention_mask=answer_mask, past_key_values=cache,
            position_ids=suffix_position, cache_position=torch.tensor([prompt_length], device=self.device),
            use_cache=True, return_dict=True,
        )
        terminal_logp = F.log_softmax(suffix.logits[:, 0].float(), dim=-1)[:, self.eos]
        candidate_logp = torch.stack((logp[owner, 0, letters], terminal_logp), dim=1).half().cpu().split(counts)
        acoustics = packed_audio.half().cpu().split(audio_lengths)

        # Generation pads earlier rows to the longest continuation. Keep the
        # first true stop token as in singleton extraction and discard later pads.
        token_rows = tokens.tolist()
        for index, row_tokens in enumerate(token_rows):
            for step, token in enumerate(row_tokens):
                if token in self.stop_ids:
                    token_rows[index] = row_tokens[:step + 1]
                    break
        raw_predictions = self.tokenizer.batch_decode(token_rows, skip_special_tokens=True)
        top_two = logp.topk(2, dim=-1).values
        margins = (top_two[..., 0] - top_two[..., 1]).tolist()
        close_calls = [
            index for index, row_tokens in enumerate(token_rows)
            if min(margins[index][:len(row_tokens)]) < GREEDY_RECHECK_MARGIN
        ]

        results = [
            self.make_payload(
                row, *gold[index], capture["prefill"][index, text_starts[index]:].half().cpu().contiguous(),
                acoustics[index], selected_logp[index, :len(token_rows[index])],
                candidate_logp[index], raw_predictions[index].strip(), ftp[index],
            )
            for index, row in enumerate(rows)
        ]
        return results, close_calls


def version_for(model_path):
    fingerprint = hashlib.sha256()
    for path in sorted(model_path.glob("*.json")):
        fingerprint.update(path.name.encode())
        fingerprint.update(path.read_bytes())
    for path in sorted(model_path.glob("*.safetensors")):
        stat = path.stat()
        fingerprint.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return f"{FEATURE_VERSION}:{fingerprint.hexdigest()}"


def run(args):
    extractor = Extractor(args.model_dir)
    letters = extractor.letter_embeddings()
    if letters.shape != (len(LETTERS) + 1, FEATURE_DIM) or not torch.isfinite(letters).all():
        raise ValueError(f"Invalid Qwen3 letter embeddings: {letters.shape}")
    emb_path = args.out / "qwen3_omni_30b_letter_embs.pt"
    pending = emb_path.with_suffix(".pt.new")
    torch.save(letters, pending)
    pending.replace(emb_path)

    if args.self_check:
        import numpy as np

        row = {"id": "synthetic-self-check", "task": "self-check", "question": "Which sound is heard?",
               "choices": ["A tone", "A dog barking"], "gold_index": 0}
        time = np.arange(32000) / 16000
        waveform = (0.1 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        result, audio = extractor.extract(row, waveform, verify=True)
        print(f"QWEN3_SELF_CHECK_COMPLETE response={result['raw_prediction']!r} "
              f"H={tuple(result['prompt_h'].shape)} A={tuple(audio.shape)} E={tuple(letters.shape)} "
              f"L={tuple(result['prediction_logp'].shape)} "
              f"peak_allocated_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
    if args.manifests is None:
        return
    version = version_for(args.model_dir)
    with AudioReader() as reader:
        for split in args.split or ("train", "val", "test"):
            extract_split(
                extractor, reader, args.manifests / f"{split}.jsonl", args.out, split,
                args.limit, int(args.min_free_gib * 2**30), args.domain,
                compress=args.compress_features, feature_version=version, progress_prefix="QWEN3",
                batch_size=args.batch_size,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", "--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--manifests", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", action="append", choices=("train", "val", "test"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--domain", choices=DOMAINS)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--compress-features", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=5)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if not args.self_check and args.manifests is None:
        parser.error("--manifests is required for dataset extraction")
    if (args.limit is not None and (args.limit < 1 or args.domain is not None)
            or not math.isfinite(args.min_free_gib) or args.min_free_gib < 0):
        parser.error("Invalid --limit, --domain or --min-free-gib")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.compress_features:
        compression_module()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".extract.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another extractor is writing to {args.out}")
        run(args)


if __name__ == "__main__":
    main()
