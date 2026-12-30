"""Paired MUSAN waveform noise evaluation of the frozen Qwen-Omni ASR confidence head."""

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

ROOT = Path("/path/to/workspace")
ASR_EXP = ROOT / "audio_calibration_final/asr_exp"
sys.path.insert(0, str(ROOT / "ASR_prompt_only_code"))
sys.path.insert(0, str(ASR_EXP))
from extract_asr import PROMPTS
from head_asr_text_ctx import AttentionAudioHead
from model import asr_edit_stats, compute_binary_metrics

CONDITIONS = (("clean", None), ("mild", 20), ("moderate", 10), ("strong", 5), ("extreme", 0))
SR = 16000
MAX_TOKENS = 128
DEVICE = "cuda:0"
TASK = "gigaspeech"  # Reuse the original English prompt and WER normalization.
MODEL = ROOT / "models/Qwen2.5-Omni-3B"
CHECKPOINT = ASR_EXP / "runs_s2_bcebrier/best.pt"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_waveform(path):
    audio, sr = sf.read(path, dtype="float32")
    if sr != SR or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Expected nonempty finite mono {SR} Hz audio: {path}")
    return audio


def waveform_power(audio):
    return float(np.mean(np.square(audio, dtype=np.float64)))


def mix(audio, noise, snr_db):
    if snr_db is None:
        return audio, 1.0, None
    speech_power = waveform_power(audio)
    noise_power = waveform_power(noise)
    if speech_power <= 0.0 or noise_power <= 0.0:
        raise ValueError("SNR requires nonzero speech and noise energy.")
    scale = math.sqrt(speech_power / noise_power) * 10 ** (-snr_db / 20)
    added = np.asarray(noise * scale, dtype=np.float32)
    mixed = audio + added
    peak = float(np.max(np.abs(mixed)))
    gain = min(1.0, 0.999 / max(peak, 1e-12))
    actual_snr = 10 * math.log10(speech_power / waveform_power(added))
    if abs(actual_snr - snr_db) > 1e-3:
        raise RuntimeError(f"Requested {snr_db} dB, mixed {actual_snr:.6f} dB")
    return mixed * gain, gain, actual_snr


class ASRScorer:
    def __init__(self):
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.bfloat16, device_map=DEVICE,
            attn_implementation="sdpa", enable_audio_output=False, local_files_only=True,
        ).eval().requires_grad_(False)
        model.disable_talker()
        self.thinker = model.thinker
        self.proc = Qwen2_5OmniProcessor.from_pretrained(MODEL, local_files_only=True)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        eos = self.thinker.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos)
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.audio_end = self.tok.convert_tokens_to_ids("<|audio_eos|>")
        self.audio_token = self.thinker.config.audio_token_index
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos[0]

        ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        self.head = AttentionAudioHead(num_heads=4, attention_dropout=0.2).to(DEVICE).eval()
        self.head.load_state_dict(ckpt["state_dict"], strict=True)
        print(f"CHECKPOINT_READY epoch={ckpt.get('epoch')} path={CHECKPOINT}", flush=True)
        self.prompt = self.proc.apply_chat_template(
            [{"role": "user", "content": [
                {"type": "audio", "audio": "input.wav"},
                {"type": "text", "text": PROMPTS[TASK]},
            ]}],
            add_generation_prompt=True, tokenize=False,
        )
        while isinstance(self.prompt, list) and len(self.prompt) == 1:
            self.prompt = self.prompt[0]
        if not isinstance(self.prompt, str):
            raise TypeError("Expected a single text prompt.")
        self.capture = None

        orig_audio = self.thinker.get_audio_features

        def capture_audio(*args, **kwargs):
            audio = orig_audio(*args, **kwargs)
            if self.capture is not None:
                self.capture["audio"] = audio.detach()
            return audio

        self.thinker.get_audio_features = capture_audio
        self.thinker.lm_head.register_forward_pre_hook(self.capture_prompt)

    def capture_prompt(self, _layer, inputs):
        if self.capture is None or "prompt_hidden" in self.capture:
            return None
        hidden = inputs[0]
        starts = self.capture["starts"]
        if hidden.shape[0] != len(starts) or hidden.shape[1] < max(starts) + 1:
            raise RuntimeError(f"Unexpected prefill hidden shape {tuple(hidden.shape)}")
        self.capture["prompt_hidden"] = [h[start:].detach() for h, start in zip(hidden, starts)]
        # Greedy decoding only reads the last prefill logit. Avoid projecting all audio tokens.
        return (hidden[:, -1:, :],)

    def transcript_embeddings(self, predictions):
        seqs = [self.tok.encode(txt, add_special_tokens=False)[:MAX_TOKENS] + [self.im_end] for txt in predictions]
        seqs = [torch.tensor(seq, dtype=torch.long, device=DEVICE) for seq in seqs]
        ids = pad_sequence(seqs, batch_first=True, padding_value=self.pad)
        last = torch.tensor([len(row) - 1 for row in seqs], device=DEVICE)
        mask = torch.arange(ids.shape[1], device=DEVICE)[None, :] <= last[:, None]
        embeddings = self.thinker.get_input_embeddings()(ids)
        states = self.thinker.model(
            attention_mask=mask.to(torch.long), inputs_embeds=embeddings, use_cache=False, return_dict=True
        ).last_hidden_state
        return F.normalize(states[torch.arange(len(seqs), device=DEVICE), last, :].float(), dim=-1)

    @torch.inference_mode()
    def score(self, audio):
        raw = self.proc(
            text=[self.prompt] * len(audio), audio=audio, return_tensors="pt",
            padding=True, use_audio_in_video=False,
        ).to(DEVICE)
        inputs = {key: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for key, v in raw.items()}
        input_ids = inputs["input_ids"]
        t_prompt = input_ids.shape[1]
        starts = [int((ids == self.audio_end).nonzero()[-1].item()) + 1 for ids in input_ids]
        audio_lengths = (input_ids == self.audio_token).sum(dim=1).tolist()
        self.capture = {"starts": starts}
        try:
            self.thinker.rope_deltas = None
            out = self.thinker.generate(
                **inputs, num_beams=1, do_sample=False, use_cache=True, max_new_tokens=MAX_TOKENS,
                eos_token_id=self.eos, pad_token_id=self.pad, return_dict_in_generate=True,
                output_logits=True, output_scores=False,
            )
            capture = self.capture
        finally:
            self.capture = None

        generated = out.sequences[:, t_prompt:]
        eos_mask = torch.zeros_like(generated, dtype=torch.bool)
        for eos in self.eos:
            eos_mask |= generated.eq(eos)
        keep = eos_mask.cumsum(dim=1).eq(0)
        token_logp = torch.stack([
            logits.float().gather(1, generated[:, j:j + 1]).squeeze(1)
            - logits.float().logsumexp(dim=1)
            for j, logits in enumerate(out.logits)
        ], dim=1)
        if token_logp.shape != generated.shape:
            raise RuntimeError("Generation logits and selected tokens are misaligned.")
        del out

        # Match English OOD scoring: average the transcript token log probabilities, excluding
        # terminal EOS. For an empty prediction, use the first generated token's log probability.
        token_counts = keep.sum(dim=1)
        mean_logp = (token_logp * keep).sum(dim=1) / token_counts.clamp_min(1)
        mean_logp = torch.where(token_counts == 0, token_logp[:, 0], mean_logp)
        ftp = token_logp[:, 0].exp()

        hyp = self.tok.batch_decode(
            [tokens[valid].tolist() for tokens, valid in zip(generated, keep)],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        hyp = [h.strip() for h in hyp]
        if capture["audio"].ndim != 2 or sum(audio_lengths) != capture["audio"].shape[0]:
            raise RuntimeError(f"Incompatible audio feature shape {tuple(capture['audio'].shape)}, {audio_lengths=}")
        audio_feats = capture["audio"].split(audio_lengths, dim=0)
        prompt_feats = capture["prompt_hidden"]
        ea = pad_sequence(audio_feats, batch_first=True).float()
        ph = pad_sequence(prompt_feats, batch_first=True).float()
        amask = torch.arange(ea.shape[1], device=DEVICE)[None, :] < torch.tensor(audio_lengths, device=DEVICE)[:, None]
        pmask = torch.arange(ph.shape[1], device=DEVICE)[None, :] < torch.tensor(
            [p.shape[0] for p in prompt_feats], device=DEVICE)[:, None]
        logits = self.head(mean_logp, ea, amask, ph, pmask,
                           transcript_emb=self.transcript_embeddings(hyp), sequential=True)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Nonfinite confidence logit")
        return [
            {"prediction": text, "ftp": f, "mean_token_probability": m, "head": conf,
             "token_count": num_tokens, "hit_max_tokens": not stopped}
            for text, f, m, conf, num_tokens, stopped in zip(
                hyp, ftp.tolist(), mean_logp.exp().tolist(), logits.sigmoid().view(-1).tolist(),
                token_counts.tolist(), eos_mask.any(dim=1).tolist(),
            )
        ]


def failure_check(records):
    return sum(row["hit_max_tokens"] for row in records)


def score_batch(scorer, audio):
    try:
        return scorer.score(audio)
    except torch.cuda.OutOfMemoryError:
        if len(audio) == 1:
            raise
    # Leave the exception context before releasing tensors retained by its traceback.
    torch.cuda.empty_cache()
    mid = len(audio) // 2
    print(f"BATCH_SPLIT after CUDA OOM: {len(audio)} -> {mid}+{len(audio)-mid}", flush=True)
    return score_batch(scorer, audio[:mid]) + score_batch(scorer, audio[mid:])


def summarize(db, expected, config, out):
    conditions = {}
    for name, snr in CONDITIONS:
        scores = [json.loads(payload) for (payload,) in db.execute(
            "SELECT row_json FROM scores WHERE condition=? ORDER BY id", (name,)
        )]
        base = {
            "snr_db": snr, "n": len(scores),
            "wer": sum(s["word_edits"] for s in scores) / sum(s["ref_words"] for s in scores),
            "exact_match": sum(s["correct"] for s in scores) / len(scores),
            "hit_max_tokens": failure_check(scores),
        }
        if snr is not None:
            measured = [s["measured_snr_db"] for s in scores]
            base["measured_snr_db"] = {"min": min(measured), "max": max(measured)}
            base["peak_normalized"] = sum(s["joint_gain"] < 1.0 for s in scores)
        for key in ("head", "ftp", "mean_token_probability"):
            base[key] = compute_binary_metrics([s["correct"] for s in scores], [s[key] for s in scores])
        conditions[name] = base
    rows = [json.loads(r[0]) for r in db.execute("SELECT row_json FROM scores ORDER BY id, condition")]
    ids_by_condition = {key: {r["id"] for r in rows if r["condition"] == key} for key in conditions}
    if not all(ids == expected for ids in ids_by_condition.values()):
        raise RuntimeError("Conditions do not cover the exact same manifest")
    tmp = out / "predictions.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(out / "predictions.jsonl")
    summary = {"protocol": config, "conditions": conditions}
    write_json(out / "summary.json", summary)
    print("ALL_COMPLETE", json.dumps(conditions, allow_nan=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--noise", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=22)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        ap.error("batch-size and limit must be positive")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(4)
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("The manifest must contain unique utterance IDs.")
    if args.limit is None and len(rows) != 2620:
        raise ValueError("Expected all 2,620 LibriSpeech test-clean utterances once.")
    rows.sort(key=lambda r: (r["duration_seconds"], r["id"]))
    if args.limit:
        sample_indices = np.linspace(0, len(rows) - 1, min(args.limit, len(rows)), dtype=int)
        rows = [rows[i] for i in sample_indices]
    noise = read_waveform(args.noise)
    if len(noise) < max(math.ceil(r["duration_seconds"] * SR) for r in rows):
        raise ValueError("Noise recording must cover the longest utterance without looping.")
    noise = noise - noise.mean(dtype=np.float64)
    expected = {row["id"] for row in rows}
    config = {
        "split": "LibriSpeech test-clean",
        "manifest_sha256": sha256(args.manifest),
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": sha256(CHECKPOINT),
        "model": str(MODEL), "prompt": PROMPTS[TASK],
        "noise": str(args.noise), "noise_sha256": sha256(args.noise),
        "noise_offset_samples": 0, "noise_dc_removed": True, "noise_sample_rate": SR,
        "snr_db": dict(CONDITIONS), "batch_size": args.batch_size, "limit": args.limit,
        "generation": "greedy, max_new_tokens=128", "log_prob": "raw LM, selected generated tokens excluding EOS",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise RuntimeError("Refusing to resume with a different evaluation protocol.")
    write_json(path, config)
    db = sqlite3.connect(args.out / "results.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS scores(id TEXT, condition TEXT, row_json TEXT, PRIMARY KEY(id, condition))")
    completed = set(db.execute("SELECT id, condition FROM scores"))
    if any(i not in expected or c not in dict(CONDITIONS) for i, c in completed):
        raise RuntimeError("Unexpected previously evaluated IDs or conditions.")

    total = len(rows) * len(CONDITIONS)
    start = time.monotonic()
    prior = len(completed)
    if prior < total:
        scorer = ASRScorer()
    start_eval = time.monotonic()
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset + args.batch_size]
        waves = {}
        for condition, snr in CONDITIONS:
            todo = [r for r in batch if (r["id"], condition) not in completed]
            if not todo:
                continue
            mix_batch = []
            for row in todo:
                rid = row["id"]
                if rid not in waves:
                    waves[rid] = read_waveform(row["audio"])
                wav = waves[rid]
                if len(noise) < len(wav):
                    raise ValueError(f"Fixed MUSAN recording is shorter than {rid}")
                mix_batch.append(mix(wav, noise[:len(wav)], snr))
            results = score_batch(scorer, [m[0] for m in mix_batch])
            inserts = []
            for row, pred, (_wav, gain, actual_snr) in zip(todo, results, mix_batch, strict=True):
                edits, words, _ = asr_edit_stats(row["ref"], pred["prediction"], TASK)
                record = {
                    "id": row["id"], "condition": condition, "reference": row["ref"],
                    "word_edits": edits, "ref_words": words, "correct": int(edits == 0),
                    "snr_db": snr, "measured_snr_db": actual_snr, "joint_gain": gain, **pred,
                }
                inserts.append((row["id"], condition, json.dumps(record, ensure_ascii=False, allow_nan=False)))
            with db:
                db.executemany("INSERT INTO scores VALUES(?, ?, ?)", inserts)
            completed.update((r["id"], condition) for r in todo)
            count = len(completed)
            elapsed = time.monotonic() - start_eval
            rate = (count - prior) / max(elapsed, 1e-9)
            status = {
                "scored": count, "total": total, "pair_rows": len(rows),
                "last_condition": condition, "elapsed_s": round(time.monotonic() - start, 2),
                "rows_per_s": round(rate, 3), "eta_s": round((total - count) / rate, 2),
            }
            write_json(args.out / "progress.json", status)
            if count == total or (offset // args.batch_size) % 5 == 0:
                print("PROGRESS", json.dumps(status), flush=True)
    summarize(db, expected, config, args.out)
    db.close()


if __name__ == "__main__":
    main()

