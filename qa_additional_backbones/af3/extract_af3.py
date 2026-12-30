"""Extract frozen AF3 features for the original ABCD prompt head."""

import argparse
from contextlib import closing
import fcntl
import hashlib
from itertools import islice
import json
import math
import re
import shutil
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path

import torch
from torch.nn import functional as F

from feature_store import compression_module, pack_dense, pack_sample, pack_tensor


LETTERS = "ABCDEFGH"
FEATURE_VERSION = "af3-abc-letter-v1"
DEFAULT_RUNNER = Path("/path/to/workspace/uncertainty2026")
DOMAINS = ("general", "speech", "qualispeech")


def prompt_for(row):
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, row["choices"]))
    return (
        "Answer the following multiple-choice question based on the audio.\n\n"
        f"Question: {row['question']}\n\n{options}\n\n"
        "Please respond with only the letter of the correct answer."
    )


def norm_text(text):
    value = unicodedata.normalize("NFKC", str(text)).casefold().replace("_", " ").strip()
    return " ".join(value.strip("\"'").rstrip(".!?。！？").split())


def match_prediction(raw, choices):
    allowed = LETTERS[:len(choices)]
    match = re.match(r"^(?:option\s+|answer\s*[:\-]?\s*)?\(?([A-H])\)?(?:\b|[\.\)\:\s]|$)", raw, re.I)
    if match and match[1].upper() in allowed:
        return allowed.index(match[1].upper())
    mentioned = {letter.upper() for letter in re.findall(r"\b([A-H])\b", raw) if letter.upper() in allowed}
    if len(mentioned) == 1:
        return allowed.index(mentioned.pop())
    normalized = norm_text(raw)
    return next((index for index, choice in enumerate(choices) if norm_text(choice) == normalized), None)


def audio_expansion_length(metadata, identifier):
    masks = metadata["sound_embed_masks"]
    valid_embeddings = [int(mask.sum().item()) for mask in masks]
    # AF3 rounds each 30-second window independently before insertion.
    native_length = sum(round(length / 10) * 10 for length in valid_embeddings)
    if native_length:
        return native_length
    if len(masks) != 1:
        raise ValueError(f"No usable AF3 acoustic windows for {identifier}")
    mask = masks[0]
    feature_mask = metadata["sound_feature_masks"][0]
    if valid_embeddings[0] <= 0 or not feature_mask.any().item() or mask.numel() < 10:
        raise ValueError(f"No usable AF3 acoustic features for {identifier}")
    # Native AF3 rounds the insertion length to multiples of 10. Preserve
    # one block when that would discard the entire short recording. The audio
    # encoder still sees the original waveform and unchanged feature mask.
    expansion_mask = mask.flatten().clone()
    expansion_mask[:10] = 1
    metadata["sound_embed_masks"][0] = expansion_mask.reshape_as(mask)
    print(f"AF3_SHORT_AUDIO {identifier} raw_embeddings={valid_embeddings[0]} expanded_embeddings=10", flush=True)
    return 10


class Extractor:
    def __init__(self, runner_path):
        sys.path.insert(0, str(runner_path))
        from run_asr_uncertainty import AF3ASRRunner

        self.runner = AF3ASRRunner()
        self.runner.model.requires_grad_(False)
        self.llm = self.runner.model.llm
        self.tokenizer = self.runner.tokenizer
        self.eos = self.runner.eos0
        self.sound_id = self.tokenizer.media_token_ids["sound"]
        letter_ids = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
        if any(len(ids) != 1 for ids in letter_ids):
            raise ValueError(f"Expected single-token option letters, found {letter_ids}")
        self.letters = torch.tensor([ids[0] for ids in letter_ids], dtype=torch.long, device="cuda")

    @torch.inference_mode()
    def letter_embeddings(self):
        ids = torch.stack((self.letters, torch.full_like(self.letters, self.eos)), dim=1)
        hidden = self.llm.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        return F.pad(F.normalize(hidden[:, -1].float().cpu(), dim=-1), (0, 0, 0, 1))

    @torch.inference_mode()
    def extract(self, row, waveform):
        count = len(row["choices"])
        if not 2 <= count <= len(LETTERS):
            raise ValueError(f"{row['id']} has {count} choices")
        gold = int(row["gold_index"])
        if not 0 <= gold < count:
            raise ValueError(f"{row['id']} has invalid gold_index={gold}")
        gold_indices = [gold]
        if row.get("split") == "test":
            gold_indices = row.get("gold_indices", gold_indices)
            if gold not in gold_indices or any(not 0 <= index < count for index in gold_indices):
                raise ValueError(f"{row['id']} has invalid gold_indices={gold_indices}")
        turns = [{"from": "human", "value": ["SOUND", prompt_for(row)]}]
        ids, media, config, metadata = self.runner._prep(waveform, turns)
        positions = (ids[0] == self.sound_id).nonzero(as_tuple=True)[0]
        window_count = len(media["sound"])
        if not window_count or positions.numel() != window_count:
            raise ValueError(
                f"AF3 audio placeholder count for {row['id']}: "
                f"{positions.numel()} placeholders for {window_count} windows"
            )
        audio_start = int(positions[0].item())
        if int(positions[-1].item()) != audio_start + window_count - 1:
            raise ValueError(f"Expected contiguous AF3 audio placeholders for {row['id']}")
        for key in ("sound_feature_masks", "sound_embed_masks"):
            masks = metadata[key]
            # The runner splits the sound tensor into windows but can leave
            # the masks for one recording as a single grouped tensor.
            if len(masks) == 1 and window_count > 1 and masks[0].shape[0] == window_count:
                masks = list(masks[0].split(1, dim=0))
            if len(masks) != window_count:
                raise ValueError(f"AF3 {key} do not match the audio windows for {row['id']}")
            metadata[key] = masks
        # Use native audio expansion, with a minimum block for short usable clips.
        audio_length = audio_expansion_length(metadata, row["id"])
        embeddings, _, mask = self.runner.model._embed(ids, media, config, None, None, metadata)
        prompt_length = embeddings.shape[1]
        audio_end = audio_start + audio_length
        if prompt_length != ids.shape[1] - window_count + audio_length or audio_end >= prompt_length:
            raise ValueError(
                f"AF3 audio/text positions do not align for {row['id']}: "
                f"input={ids.shape[1]} embedded={prompt_length} audio={audio_length}"
            )
        acoustic = embeddings[0, audio_start:audio_end].half().cpu().contiguous()

        captured = {}

        def capture_prefill(_model, _args, result):
            if "hidden" not in captured:
                hidden = result.last_hidden_state
                if hidden.shape[1] != prompt_length:
                    raise ValueError(f"Expected {prompt_length} prefill positions, got {hidden.shape}")
                captured["hidden"] = hidden[0, audio_end:].half().cpu().contiguous()

        hook = self.llm.model.register_forward_hook(capture_prefill)
        try:
            output = self.llm.generate(
                inputs_embeds=embeddings,
                attention_mask=mask,
                max_new_tokens=16,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=self.eos,
                eos_token_id=self.eos,
                return_dict_in_generate=True,
                output_logits=True,
            )
        finally:
            hook.remove()
        generated = output.sequences[0]
        if generated.numel() == 0 or len(output.logits) != generated.numel():
            raise ValueError(f"AF3 generated IDs and logits do not align for {row['id']}")
        step_logp = torch.cat(output.logits, dim=0).float().log_softmax(dim=-1)
        prediction_logp = step_logp.gather(1, generated[:, None]).squeeze(1)
        raw = self.tokenizer.decode(generated.tolist(), skip_special_tokens=True).strip()
        index = match_prediction(raw, row["choices"])

        # Score [candidate letter, EOS] with teacher forcing on the shared AF3 prefill.
        letters = self.letters[:count]
        prefix = output.past_key_values
        if prefix.get_seq_length() < prompt_length:
            raise ValueError(f"Incomplete generation cache for {row['id']}")
        prefix.crop(prompt_length)
        prefix.batch_repeat_interleave(count)
        one = torch.ones_like(mask[:, :1])
        suffix_mask = torch.cat((mask, one), dim=1).expand(count, -1)
        suffix = self.llm(
            input_ids=letters[:, None],
            attention_mask=suffix_mask,
            past_key_values=prefix,
            cache_position=torch.tensor([prompt_length], device=letters.device),
            use_cache=True,
            return_dict=True,
        )
        eos_logp = suffix.logits[:, 0].float().log_softmax(dim=-1)[:, self.eos]
        candidate_logp = torch.stack((step_logp[0, letters], eos_logp), dim=1).half().cpu()
        result = {
            "id": row["id"],
            "task": row["task"],
            "question": row["question"],
            "choices": row["choices"],
            "prompt_h": captured["hidden"],
            "prediction_logp": prediction_logp.half().cpu(),
            "candidate_logp": list(candidate_logp.unbind()),
            "prediction_index": index,
            "gold_index": gold,
            "correct": index in gold_indices,
            "ftp": math.exp(float(step_logp[0].max())),
            "raw_prediction": raw,
        }
        if len(gold_indices) > 1:
            result["gold_indices"] = gold_indices
        if "domain" in row:
            result["domain"] = row["domain"]
        for features in (result["prompt_h"], result["prediction_logp"], candidate_logp, acoustic):
            if not torch.isfinite(features).all():
                raise ValueError(f"AF3 produced nonfinite features for {row['id']}")
        return result, acoustic


def load_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def extract_split(extractor, reader, manifest, output, split, limit, min_free_bytes, domain=None,
                  *, compress=False, feature_version=FEATURE_VERSION, progress_prefix="AF3", batch_size=1):
    if batch_size < 1:
        raise ValueError("Extraction batch size must be positive")
    manifest_rows = load_rows(manifest)
    manifest_count = len(manifest_rows)
    if limit is not None and domain is not None:
        raise ValueError("--domain and --limit cannot be combined")
    eligible = manifest_rows if limit is None else manifest_rows[:limit]
    eligible_ids = {row["id"] for row in eligible}
    if len(eligible_ids) != len(eligible):
        raise ValueError(f"Duplicate sample IDs in {manifest}")
    rows = eligible if domain is None else [row for row in eligible if row.get("domain") == domain]
    if not rows:
        scope = f" for domain {domain}" if domain else ""
        raise ValueError(f"No rows{scope} in {manifest}")
    identity = hashlib.sha256(manifest.read_bytes()).hexdigest()
    meta = json.dumps({"manifest_sha256": identity, "version": feature_version, "limit": limit}, sort_keys=True)
    db_path = output / f"{split}.sqlite"
    progress_scope = f"{split}/{domain}" if domain else split
    pack_audio = pack_tensor if compress else pack_dense
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS audio (key TEXT PRIMARY KEY, payload BLOB NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS samples (id TEXT PRIMARY KEY, audio_key TEXT NOT NULL, payload BLOB NOT NULL)")
        old_meta = conn.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
        if old_meta and old_meta[0] != meta:
            raise ValueError(f"Cache identity mismatch for {db_path}")
        conn.execute("INSERT OR IGNORE INTO metadata VALUES ('identity', ?)", (meta,))
        conn.commit()
        done = {identifier for identifier, in conn.execute("SELECT id FROM samples")}
        if not done <= eligible_ids:
            raise ValueError(f"Unexpected cached ID for {manifest}: {next(iter(done - eligible_ids))}")
        scope_done = sum(row["id"] in done for row in rows)
        seen_audio = {key for key, in conn.execute("SELECT key FROM audio")}
        start = time.monotonic()
        pending = 0
        prev_key = None
        remaining = (row for row in rows if row["id"] not in done)
        while batch := list(islice(remaining, batch_size)):
            if (batch_size > 1 or pending % 25 == 0) and shutil.disk_usage(db_path.resolve().parent).free < min_free_bytes:
                raise OSError(f"Reached cache space limit for {db_path}. Rerun after adding storage.")
            keys, waveforms = [], []
            for row in batch:
                key = row.get("audio_key") or json.dumps(row["audio_ref"], sort_keys=True)
                if key != prev_key:
                    ref = row["audio_ref"]
                    if not Path(ref["path"]).is_absolute():
                        ref = dict(ref, path=str(manifest.parent.parent / ref["path"]))
                    waveform, sample_rate = reader.load(ref, target_sr=16000)
                    if sample_rate != 16000 or len(waveform) == 0:
                        raise ValueError(f"Invalid audio for {row['id']}")
                    prev_key = key
                keys.append(key)
                waveforms.append(waveform)

            if batch_size == 1:
                extracted = [extractor.extract(batch[0], waveforms[0])]
            else:
                extracted = list(extractor.extract_batch(batch, waveforms))
                if len(extracted) != len(batch) or any(
                    payload["id"] != row["id"] for row, (payload, _) in zip(batch, extracted)
                ):
                    raise ValueError("Batch extraction results do not match input row order")

            for row, key, (payload, audio) in zip(batch, keys, extracted):
                if key not in seen_audio:
                    conn.execute("INSERT INTO audio VALUES (?, ?)", (key, pack_audio(audio)))
                    seen_audio.add(key)
                conn.execute("INSERT INTO samples VALUES (?, ?, ?)", (row["id"], key, pack_sample(payload, compress=compress)))
                pending += 1
                if pending == 1 or pending % 25 == 0 or scope_done + pending == len(rows):
                    conn.commit()
                    elapsed = time.monotonic() - start
                    print(f"{progress_prefix}_EXTRACT {progress_scope} {scope_done+pending}/{len(rows)} "
                          f"rate={pending/max(elapsed, 0.01):.2f}q/s audio={len(seen_audio)}", flush=True)
        total_done = len(done) + pending
        complete = total_done == manifest_count
        if complete:
            conn.execute("INSERT OR REPLACE INTO metadata VALUES ('complete', ?)", (str(total_done),))
        else:
            conn.execute("DELETE FROM metadata WHERE key='complete'")
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    if domain:
        print(f"{progress_prefix}_DOMAIN_EXTRACT_COMPLETE {split} domain={domain} rows={len(rows)} "
              f"split_rows={total_done}/{manifest_count} db={db_path}", flush=True)
    if complete:
        print(f"{progress_prefix}_EXTRACT_COMPLETE {split} rows={total_done} db={db_path}", flush=True)
    elif limit is not None:
        print(f"{progress_prefix}_LIMIT_EXTRACT_COMPLETE {split} rows={total_done}/{manifest_count} db={db_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", action="append", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--domain", choices=DOMAINS, help="Extract only this domain in each selected split")
    parser.add_argument("--compress-features", action="store_true", help="Write new H and A tensors with lossless zstd compression")
    parser.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    parser.add_argument("--min-free-gib", type=float, default=5)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if not args.self_check and args.manifests is None:
        parser.error("--manifests required for dataset extraction")
    if not math.isfinite(args.min_free_gib) or args.min_free_gib < 0:
        parser.error("--min-free-gib must be a nonnegative number")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.limit is not None and args.domain is not None:
        parser.error("--domain and --limit cannot be combined")
    if args.compress_features:
        compression_module()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".extract.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another AF3 extractor is writing to {args.out}")
        run(args)


def run(args):
    extractor = Extractor(args.runner)
    letter_embeddings = extractor.letter_embeddings()
    if letter_embeddings.shape != (9, 3584) or not torch.isfinite(letter_embeddings).all():
        raise ValueError(f"Invalid AF3 letters tensor: {letter_embeddings.shape}")
    temp_letters = args.out / "af3_letter_embs.pt.new"
    torch.save(letter_embeddings, temp_letters)
    temp_letters.replace(args.out / "af3_letter_embs.pt")
    if args.self_check:
        import numpy as np

        row = {"id": "synthetic-self-check", "task": "self-check", "question": "Which sound is heard?",
               "choices": ["A tone", "A dog barking"], "gold_index": 0}
        waveform = (0.1 * np.sin(np.arange(32000) * (2 * np.pi * 440 / 16000))).astype(np.float32)
        payload, acoustic = extractor.extract(row, waveform)
        print(f"AF3_SELF_CHECK_COMPLETE response={payload['raw_prediction']!r} "
              f"H={tuple(payload['prompt_h'].shape)} A={tuple(acoustic.shape)} E={tuple(letter_embeddings.shape)} "
              f"prediction_L={tuple(payload['prediction_logp'].shape)} "
              f"candidate_L={tuple(torch.stack(payload['candidate_logp']).shape)}", flush=True)
        return

    from audio_io import AudioReader

    with AudioReader() as reader:
        for split in args.split or ["train", "val", "test"]:
            extract_split(
                extractor, reader, args.manifests / f"{split}.jsonl", args.out, split,
                args.limit, int(args.min_free_gib * 2**30), args.domain, compress=args.compress_features,
            )


if __name__ == "__main__":
    main()
