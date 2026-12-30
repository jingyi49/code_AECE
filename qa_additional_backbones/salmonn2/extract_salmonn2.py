"""Extract frozen SALMONN-2 features for the shared multiple-choice QA head."""

import argparse
import fcntl
import hashlib
import math
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


SHARED_SOURCE = Path(os.environ.get(
    "SALMONN2_SHARED_SOURCE_DIR",
    Path(__file__).resolve().parents[1] / "af3_3dom_qa_20261209",
))
sys.path.insert(0, str(SHARED_SOURCE))
from audio_io import AudioReader
from extract_af3 import DOMAINS, LETTERS, extract_split, match_prediction, prompt_for
from feature_store import compression_module


DEFAULT_MODEL = Path("/path/to/workspace/models/SALMONN-2-8B")
FEATURE_DIM = 4096
FEATURE_VERSION = "salmonn2-abc-letter-v1"


class Extractor:
    def __init__(self, model_path):
        from transformers import AutoModelForCausalLM, AutoProcessor

        print(f"SALMONN2_LOAD {model_path}", flush=True)
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True, fix_mistral_regex=False,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
        ).eval().requires_grad_(False)
        self.processor.prepare_model(self.model)
        self.llm = self.model.base_llm
        self.device = self.llm.get_input_embeddings().weight.device
        self.tokenizer = self.processor.tokenizer
        self.audio_start_id = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.audio_end_id = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        eos = self.llm.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos)
        letter_ids = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
        if any(len(ids) != 1 for ids in letter_ids):
            raise ValueError(f"Expected single-token option letters, found {letter_ids}")
        self.letters = torch.tensor([ids[0] for ids in letter_ids], dtype=torch.long, device=self.device)
        self.cached_waveform = None
        self.cached_audio = None
        self.cached_acoustic = None

    @torch.inference_mode()
    def letter_embeddings(self):
        ids = torch.stack((self.letters, torch.full_like(self.letters, self.eos[0])), dim=1)
        hidden = self.llm.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        return F.pad(F.normalize(hidden[:, -1].float().cpu(), dim=-1), (0, 0, 0, 1))

    def prepare_input(self, waveform, prompt, identifier):
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{self.processor.audio_placeholder}{prompt}"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ).replace(self.processor.audio_placeholder, self.processor.model_audio_placeholder)
        encoded = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(self.device)
        ids, mask = encoded["input_ids"], encoded["attention_mask"]
        starts = (ids[0] == self.audio_start_id).nonzero(as_tuple=True)[0]
        if starts.numel() != 1:
            raise ValueError(f"Expected one SALMONN-2 audio placeholder for {identifier}")
        audio_start = int(starts.item()) + 1
        if audio_start >= ids.shape[1] or int(ids[0, audio_start]) != self.audio_end_id:
            raise ValueError(f"Missing SALMONN-2 audio end marker for {identifier}")

        if waveform is self.cached_waveform:
            text = self.llm.get_input_embeddings()(ids)
            acoustic = self.cached_audio
            embeddings = torch.cat((text[:, :audio_start], acoustic, text[:, audio_start:]), dim=1)
            extended = mask.new_ones((1, acoustic.shape[1]))
            mask = torch.cat((mask[:, :audio_start], extended, mask[:, audio_start:]), dim=1)
        else:
            features = self.processor._extract_fbank({"array": waveform, "sampling_rate": 16000})
            embeddings, mask = self.model.prepare_multimodal_inputs(
                input_ids=ids, attention_mask=mask,
                audio_features=features[None].to(self.device),
                audio_lengths=torch.tensor([len(features)], dtype=torch.long, device=self.device),
                audio_counts=torch.ones(1, dtype=torch.long, device=self.device),
            )
            inserted = embeddings.shape[1] - ids.shape[1]
            if inserted <= 0:
                raise ValueError(f"No usable SALMONN-2 acoustic embeddings for {identifier}")
            acoustic = embeddings[:, audio_start:audio_start + inserted].clone()
            self.cached_waveform = waveform
            self.cached_audio = acoustic
            self.cached_acoustic = acoustic[0].half().cpu().contiguous()
        # SALMONN-2 inserts projected audio and timestamp embeddings before
        # the closing delimiter. H starts with the following text token.
        text_start = audio_start + acoustic.shape[1] + 1
        if text_start >= embeddings.shape[1] or embeddings.shape[1] != mask.shape[1]:
            raise ValueError(f"SALMONN-2 acoustic and text positions do not align for {identifier}")
        return embeddings, mask, text_start, self.cached_acoustic

    @torch.inference_mode()
    def extract(self, row, waveform):
        identifier = row["id"]
        choices = row["choices"]
        count = len(choices)
        gold = int(row["gold_index"])
        if not 2 <= count <= len(LETTERS) or not 0 <= gold < count:
            raise ValueError(f"Invalid choices or gold_index for {identifier}")
        gold_indices = row.get("gold_indices", [gold]) if row.get("split") == "test" else [gold]
        if gold not in gold_indices or any(not 0 <= index < count for index in gold_indices):
            raise ValueError(f"Invalid gold_indices for {identifier}: {gold_indices}")

        embeddings, mask, text_start, acoustic = self.prepare_input(waveform, prompt_for(row), identifier)
        prompt_length = embeddings.shape[1]
        capture = {}

        def capture_prefill(_model, _args, result):
            if "prompt_h" not in capture:
                hidden = result.last_hidden_state
                if hidden.shape[1] != prompt_length:
                    raise ValueError(f"Unexpected SALMONN-2 prefill shape for {identifier}: {tuple(hidden.shape)}")
                capture["prompt_h"] = hidden[0, text_start:].half().cpu().contiguous()

        handle = self.llm.model.register_forward_hook(capture_prefill)
        try:
            generated_output = self.llm.generate(
                inputs_embeds=embeddings, attention_mask=mask, max_new_tokens=16,
                do_sample=False, num_beams=1, use_cache=True,
                pad_token_id=self.eos[0], eos_token_id=self.eos,
                return_dict_in_generate=True, output_logits=True,
            )
        finally:
            handle.remove()
        token_ids = generated_output.sequences[0]
        if not token_ids.numel() or len(generated_output.logits) != token_ids.numel():
            raise ValueError(f"SALMONN-2 generation and logits do not align for {identifier}")
        step_logp = F.log_softmax(torch.cat(generated_output.logits).float(), dim=-1)
        selected_logp = step_logp.gather(1, token_ids[:, None]).squeeze(1).half().cpu()
        raw = self.tokenizer.decode(token_ids.tolist(), skip_special_tokens=True).strip()
        option = match_prediction(raw, choices)

        # Reuse the original prefill for teacher forcing of every option
        # letter. The first-position logits supply p(letter); the new forward
        # on that letter supplies p(EOS | letter).
        cache = generated_output.past_key_values
        if cache is None or cache.get_seq_length() < prompt_length:
            raise ValueError(f"Incomplete SALMONN-2 prefill cache for {identifier}")
        cache.crop(prompt_length)
        cache.batch_repeat_interleave(count)
        letters = self.letters[:count]
        answer_mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1).expand(count, -1)
        suffix = self.llm(
            input_ids=letters[:, None], attention_mask=answer_mask, past_key_values=cache,
            cache_position=torch.tensor([prompt_length], device=self.device), use_cache=True, return_dict=True,
        )
        terminal_logp = F.log_softmax(suffix.logits[:, 0].float(), dim=-1)[:, self.eos[0]]
        candidate_logp = torch.stack((step_logp[0, letters], terminal_logp), dim=1).half().cpu()
        prompt_h = capture["prompt_h"]
        if not all(torch.isfinite(value).all() for value in (prompt_h, acoustic, selected_logp, candidate_logp)):
            raise ValueError(f"Non-finite SALMONN-2 features for {identifier}")
        result = {
            "id": identifier, "task": row["task"], "question": row["question"], "choices": choices,
            "prompt_h": prompt_h, "prediction_logp": selected_logp,
            "candidate_logp": list(candidate_logp.unbind()), "prediction_index": option,
            "gold_index": gold, "correct": option in gold_indices, "raw_prediction": raw,
            "ftp": math.exp(float(step_logp[0].max())),
        }
        if len(gold_indices) > 1:
            result["gold_indices"] = gold_indices
        if "domain" in row:
            result["domain"] = row["domain"]
        return result, acoustic


def version_for(model_path):
    fingerprint = hashlib.sha256()
    for path in sorted(model_path.glob("*.json")):
        fingerprint.update(path.name.encode())
        fingerprint.update(path.read_bytes())
    for path in sorted(model_path.glob("*.safetensors")):
        stat = path.stat()
        fingerprint.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return f"{FEATURE_VERSION}:{fingerprint.hexdigest()}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--manifests", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", action="append", choices=("train", "val", "test"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--domain", choices=DOMAINS)
    parser.add_argument("--compress-features", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=5)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if not args.self_check and args.manifests is None:
        parser.error("--manifests is required for dataset extraction")
    if (args.limit is not None and (args.limit < 1 or args.domain is not None)
            or not math.isfinite(args.min_free_gib) or args.min_free_gib < 0):
        parser.error("Invalid --limit, --domain or --min-free-gib")
    if args.compress_features:
        compression_module()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".extract.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another extractor is writing to {args.out}")
        run(args)


def run(args):
    extractor = Extractor(args.model)
    version = version_for(args.model)
    emb_path = args.out / "salmonn2_letter_embs.pt"
    letters = extractor.letter_embeddings()
    if letters.shape != (len(LETTERS) + 1, FEATURE_DIM) or not torch.isfinite(letters).all():
        raise ValueError(f"Invalid SALMONN-2 letter embeddings: {letters.shape}")
    pending = emb_path.with_suffix(".pt.new")
    torch.save(letters, pending)
    pending.replace(emb_path)

    if args.self_check:
        import numpy as np

        row = {"id": "synthetic-self-check", "task": "self-check", "question": "Which sound is heard?",
               "choices": ["A tone", "A dog barking"], "gold_index": 0}
        waveform = (0.1 * np.sin(np.arange(32000) * (2 * np.pi * 440 / 16000))).astype(np.float32)
        first, audio = extractor.extract(row, waveform)
        repeated, repeated_audio = extractor.extract(row, waveform)
        if not torch.equal(audio, repeated_audio) or first["raw_prediction"] != repeated["raw_prediction"]:
            raise ValueError("SALMONN-2 cached audio differs from the native preparation")
        torch.testing.assert_close(first["prompt_h"], repeated["prompt_h"], rtol=0.0, atol=0.0)
        print(f"SALMONN2_SELF_CHECK_COMPLETE response={first['raw_prediction']!r} "
              f"H={tuple(first['prompt_h'].shape)} A={tuple(audio.shape)} E={tuple(letters.shape)} "
              f"L={tuple(first['prediction_logp'].shape)}", flush=True)
        return

    with AudioReader() as reader:
        for split in args.split or ("train", "val", "test"):
            extract_split(
                extractor, reader, args.manifests / f"{split}.jsonl", args.out, split,
                args.limit, int(args.min_free_gib * 2**30), args.domain,
                compress=args.compress_features, feature_version=version, progress_prefix="SALMONN2",
            )


if __name__ == "__main__":
    main()
