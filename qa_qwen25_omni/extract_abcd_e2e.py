"""End-to-end frozen Qwen2.5-Omni-3B extractor using standard A. B. C. D. MCQ prompt:

Answer the following multiple-choice question based on the audio.

Question: <question>

A. <choice 0>
B. <choice 1>
...

Please respond with only the letter of the correct answer.
"""
import argparse
import hashlib
import io
import json
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, "/path/to/scratch/audiomcq_attention_cem_20261123")
from extract_features import HIDDEN_DIM, TOKEN_DIM
from prepare_data import AudioReader

LETTERS = "ABCDEFGH"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", str(text)).casefold().replace("_", " ").strip()
    return " ".join(cleaned.strip("\"'").rstrip(".!?。！？").split())


def abcd_prompt(row: dict) -> str:
    choices = row["choices"]
    lines = [f"{LETTERS[i]}. {c}" for i, c in enumerate(choices)]
    return (
        "Answer the following multiple-choice question based on the audio.\n\n"
        f"Question: {row['question']}\n\n"
        + "\n".join(lines) + "\n\n"
        "Please respond with only the letter of the correct answer."
    )


def match_letter_prediction(raw_pred: str, choices: list[str]) -> tuple[int | None, str]:
    s = raw_pred.strip()
    K = len(choices)
    valid = LETTERS[:K]
    # 1. Leading letter match: "A", "A.", "(A)", "Option A", "Answer: B"
    m = re.match(r"^(?:option\s+|answer\s*[:\-]?\s*)?\(?([A-H])\)?(?:\b|[\.\)\:\s]|$)", s, re.I)
    if m:
        ch = m.group(1).upper()
        if ch in valid:
            return valid.index(ch), "matched"
    # 2. Standalone letter if unique
    lets = [x.upper() for x in re.findall(r"\b([A-H])\b", s) if x.upper() in valid]
    if len(set(lets)) == 1:
        return valid.index(lets[0]), "matched"
    # 3. Fallback: exact normalized choice text match
    ns = norm_text(s)
    for i, c in enumerate(choices):
        if ns == norm_text(c):
            return i, "matched"
    return None, "unmatched"


def load_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def shard_for(identifier: str, num_shards: int) -> int:
    return int(hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:8], 16) % num_shards


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save-letter-embs", type=Path, default=None)
    ap.add_argument("--is-val", action="store_true")
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--batch-commit", type=int, default=32)
    args = ap.parse_args()

    import torch
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    rows = load_manifest(args.manifest)
    shard_rows = [r for r in rows if shard_for(r["id"], args.num_shards) == args.shard_index]

    args.out.mkdir(parents=True, exist_ok=True)
    db_path = args.out / f"features-{args.shard_index:05d}-of-{args.num_shards:05d}.sqlite"
    con = sqlite3.connect(db_path, timeout=60)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("CREATE TABLE IF NOT EXISTS samples (key TEXT PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload BLOB NOT NULL)")
    con.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    con.commit()

    done_ids = {r[0] for r in con.execute("SELECT id FROM samples")}
    todo = [r for r in shard_rows if r["id"] not in done_ids]

    def _io_sort_key(r):
        ref = r.get("audio_ref", {})
        return (str(ref.get("kind", "")), str(ref.get("tar", ref.get("path", ""))), int(ref.get("offset", 0) or 0), str(ref.get("member", "")))
    todo.sort(key=_io_sort_key)

    print(f"ABCD_SHARD {args.shard_index}/{args.num_shards}: total={len(shard_rows)}, done={len(done_ids)}, todo={len(todo)}", flush=True)
    if not todo and (args.save_letter_embs is None or args.save_letter_embs.exists()):
        con.close()
        return 0

    audio_reader = AudioReader()
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        enable_audio_output=False,
        local_files_only=True,
    ).eval().requires_grad_(False)
    model.disable_talker()
    thinker = model.thinker
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model, local_files_only=True)
    tok = processor.tokenizer
    emb_weight = thinker.get_input_embeddings().weight

    eos_cfg = thinker.generation_config.eos_token_id
    eos_ids = [eos_cfg] if isinstance(eos_cfg, int) else list(eos_cfg)
    primary_eos = eos_ids[0]

    if args.save_letter_embs is not None:
        ew = emb_weight.detach().float().cpu()
        letter_embs = torch.zeros((9, HIDDEN_DIM), dtype=torch.float32)
        for i, ch in enumerate(LETTERS):
            tid = tok.encode(ch, add_special_tokens=False)
            assert len(tid) == 1, f"Expected single token for {ch}, got {tid}"
            letter_embs[i] = ew[tid[0]]
        args.save_letter_embs.parent.mkdir(parents=True, exist_ok=True)
        torch.save(letter_embs, args.save_letter_embs)
        print(f"SAVED_QWEN_LETTER_EMBS: {args.save_letter_embs}", flush=True)

    state = {}
    def _pre_lm_head(_module, inputs):
        h = inputs[0]
        if state["mode"] == "generate":
            if "prompt_h_all" not in state:
                state["prompt_h_all"] = h[0].detach()
            h = h[:, -1:, :]
        else:
            h = h[:, state["start"]:, :]
        state["h"] = h.detach()
        return (h,)

    def _post_lm_head(_module, _inputs, output):
        if state["mode"] == "generate":
            state["logits"] = output[0, -1].detach()

    orig_audio = thinker.get_audio_features
    def _capture_audio(*a, **kw):
        if "audio" not in state:
            state["audio"] = orig_audio(*a, **kw).detach()
        return state["audio"]

    thinker.lm_head.register_forward_pre_hook(_pre_lm_head)
    thinker.lm_head.register_forward_hook(_post_lm_head)
    thinker.get_audio_features = _capture_audio

    audio_token_id = getattr(thinker.config, "audio_token_index", None)
    if audio_token_id is None:
        audio_token_id = tok.convert_tokens_to_ids("<|AUDIO|>")
    audio_eos_id = tok.convert_tokens_to_ids("<|audio_eos|>")

    def pack_tokens(h, logits, ids):
        lp = logits.float().log_softmax(-1)
        selected = lp.gather(1, ids[:, None])
        embs = thinker.get_input_embeddings()(ids).float()
        val = torch.cat([h.float(), selected, lp.topk(4, dim=-1).values, embs], dim=-1).half().cpu()
        assert val.shape == (len(ids), TOKEN_DIM) and torch.isfinite(val).all()
        return val

    def teacher_force(inputs, token_ids):
        ids = torch.tensor(token_ids, device="cuda:0", dtype=torch.long)
        state["mode"] = "candidate"
        state["start"] = inputs.input_ids.shape[1] - 1
        x = dict(inputs)
        x["input_ids"] = torch.cat([inputs.input_ids, ids[:-1][None]], dim=1)
        x["attention_mask"] = torch.cat([
            inputs.attention_mask,
            torch.ones((1, len(ids) - 1), device="cuda:0", dtype=inputs.attention_mask.dtype),
        ], dim=1)
        thinker.rope_deltas = None
        out = thinker(**x, use_cache=False, return_dict=True)
        b = pack_tokens(state["h"][0], out.logits[0], ids)
        del out
        return b

    t0 = time.monotonic()
    pending = 0
    n_correct = 0
    n_matched = 0
    task_stats = {}
    with torch.inference_mode():
        for idx, row in enumerate(todo, 1):
            state.clear()
            state["mode"] = "generate"
            waveform, sr = audio_reader.load(row, target_sr=16000)
            if sr != 16000 or not len(waveform):
                raise ValueError(f"Invalid audio: {row['id']}")
            prompt = abcd_prompt(row)
            messages = [{"role": "user", "content": [
                {"type": "audio", "audio": "manifest-audio"},
                {"type": "text", "text": prompt},
            ]}]
            text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            while isinstance(text, list) and len(text) == 1:
                text = text[0]
            inputs = processor(text=[text], audio=[waveform], return_tensors="pt", padding=True)
            inputs = inputs.to("cuda:0").to(torch.bfloat16)

            class Stream:
                def __init__(self):
                    self.first = True
                    self.ids = []
                    self.hs = []
                    self.logits = []
                def put(self, val):
                    if self.first:
                        self.first = False
                        return
                    tid = int(val.reshape(-1)[0].item())
                    self.ids.append(tid)
                    self.hs.append(state["h"][0, 0].detach())
                    self.logits.append(state["logits"].detach())
                def end(self):
                    pass

            stream = Stream()
            thinker.rope_deltas = None
            thinker.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False,
                use_cache=True,
                pad_token_id=primary_eos,
                streamer=stream,
            )
            gen_ids = stream.ids
            if not gen_ids:
                raise ValueError(f"Empty generation for {row['id']}")
            terminated = gen_ids[-1] in eos_ids
            pred_h_stack = torch.stack(stream.hs, dim=0)
            pred_l_stack = torch.stack(stream.logits, dim=0)
            pred_tids = torch.tensor(gen_ids, device="cuda:0", dtype=torch.long)
            prediction_b = pack_tokens(pred_h_stack, pred_l_stack, pred_tids)

            clean_ids = [t for t in gen_ids if t not in eos_ids]
            raw_pred = tok.decode(clean_ids, skip_special_tokens=True).strip()
            pred_idx, match_status = match_letter_prediction(raw_pred, row["choices"])
            gold_idx = int(row["gold_index"])
            correct = bool(pred_idx is not None and pred_idx == gold_idx)
            n_correct += int(correct)
            n_matched += int(match_status == "matched")
            tk = row["task"]
            ts = task_stats.setdefault(tk, [0, 0])
            ts[0] += int(correct)
            ts[1] += 1

            h_all = state["prompt_h_all"]
            ids_list = inputs["input_ids"][0].tolist()
            start_idx = 0
            for pos in range(len(ids_list) - 1, -1, -1):
                if ids_list[pos] == audio_token_id:
                    start_idx = pos + 1
                    if start_idx < len(ids_list) and ids_list[start_idx] == audio_eos_id:
                        start_idx += 1
                    break
            prompt_h = h_all[start_idx:].half().cpu()
            audio_e = state["audio"].half().cpu()
            if audio_e.ndim == 3:
                audio_e = audio_e[0]

            cand_bs = []
            cand_tids = []
            lm_mean_logp = []
            for ci in range(len(row["choices"])):
                c_tids = tok.encode(LETTERS[ci], add_special_tokens=False) + [primary_eos]
                cb = teacher_force(inputs, c_tids)
                cand_bs.append(cb)
                cand_tids.append(c_tids)
                lm_mean_logp.append(float(cb[:, HIDDEN_DIM].float().mean().item()))

            sample = {
                "id": row["id"],
                "task": row["task"],
                "split": row["split"],
                "source_group": row["source_group"],
                "question": row["question"],
                "choices": row["choices"],
                "answer": row["answer"],
                "gold_index": gold_idx,
                "raw_prediction": raw_pred,
                "prediction": row["choices"][pred_idx] if pred_idx is not None else raw_pred,
                "prediction_index": pred_idx,
                "match_status": match_status,
                "correct": correct,
                "prediction_token_ids": gen_ids,
                "prediction_b": prediction_b,
                "b": cand_bs,
                "token_ids": cand_tids,
                "lm_mean_logp": lm_mean_logp,
                "e": audio_e,
                "prompt_h": prompt_h,
                "prompt": prompt,
                "terminated": terminated,
                "audio_seconds": len(waveform) / float(sr),
                "sample_rate": sr,
                "audio_ref": row["audio_ref"],
            }

            key = hashlib.sha256(row["id"].encode("utf-8")).hexdigest()
            buf = io.BytesIO()
            torch.save(sample, buf)
            con.execute("INSERT INTO samples VALUES (?,?,?)", (key, row["id"], buf.getvalue()))
            pending += 1
            if pending >= args.batch_commit:
                con.commit()
                pending = 0
            if idx % 250 == 0 or idx == len(todo):
                dt = time.monotonic() - t0
                print(f"ABCD shard={args.shard_index} {idx}/{len(todo)} ({dt:.1f}s, {idx/max(dt,1e-3):.2f} q/s) base_acc={n_correct/idx:.4f} matched={n_matched/idx:.4f} last_raw={raw_pred!r}", flush=True)

    msha = sha256(args.manifest)
    meta = {
        "identity": {"schema_version": 1, "role": "abcd_e2e", "manifest_sha256": msha, "records": len(shard_rows)},
        "schema_version": 1,
        "complete": True,
        "expected_records": len(shard_rows),
        "records": len(shard_rows),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "manifest_sha256": msha,
    }
    if args.is_val:
        meta["validation_role"] = "checkpoint_selection_mmau_mmar"
    for k, v in meta.items():
        con.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", (k, json.dumps(v, sort_keys=True, ensure_ascii=False)))
    con.commit()
    con.close()
    print(f"ABCD_SHARD_COMPLETE {args.shard_index} records={len(shard_rows)} task_stats={ {k: f'{v[0]}/{v[1]}={v[0]/v[1]:.4f}' for k, v in task_stats.items()} }", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
