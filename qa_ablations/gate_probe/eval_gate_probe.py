"""End-to-end streaming MMSU evaluation for Qwen2.5-Omni-3B + trained AttentionAudioHead checkpoints.
Reuses exact abcd_prompt, feature extraction, and head forward pass without saving a multi-GB cache.
Also computes First-Token Probability (FTP), Mean-Token Prob, and Candidate Softmax Prob baselines.
"""
import argparse
import importlib.util
import json
import math
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/path/to/scratch/audiomcq_attention_cem_20261123")
from extract_features import HIDDEN_DIM, TOKEN_DIM
from prepare_data import AudioReader

LETTERS = "ABCDEFGH"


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
    m = re.match(r"^(?:option\s+|answer\s*[:\-]?\s*)?\(?([A-H])\)?(?:\b|[\.\)\:\s]|$)", s, re.I)
    if m:
        ch = m.group(1).upper()
        if ch in valid:
            return valid.index(ch), "matched"
    lets = [x.upper() for x in re.findall(r"\b([A-H])\b", s) if x.upper() in valid]
    if len(set(lets)) == 1:
        return valid.index(lets[0]), "matched"
    ns = norm_text(s)
    for i, c in enumerate(choices):
        if ns == norm_text(c):
            return i, "matched"
    return None, "unmatched"


def load_head(head_source: Path, ckpt_path: Path, device: str):
    spec = importlib.util.spec_from_file_location("mmsu_head_mod", head_source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.AttentionAudioHead().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def compute_auroc(scores, labels):
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(scores, dtype=np.float64)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    sp, sy = p[order], y[order]
    ranks = np.empty(len(sp), dtype=np.float64)
    i = 0
    while i < len(sp):
        j = i + 1
        while j < len(sp) and sp[j] == sp[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[sy == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def compute_metrics(rows, score_key, rerank_key=None):
    y = np.asarray([int(r["correct"]) for r in rows], dtype=np.float64)
    p = np.asarray([float(r[score_key]) for r in rows], dtype=np.float64)
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        mask = (p >= lo) & (p <= hi if b == 9 else p < hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    res = {
        "n": len(rows),
        "base_accuracy": float(y.mean()),
        "accuracy": float(((p >= 0.5).astype(np.float64) == y).mean()),
        "auroc": compute_auroc(p, y),
        "brier": float(((p - y) ** 2).mean()),
        "ece": float(ece),
        "mean_confidence": float(p.mean()),
    }
    if rerank_key is not None:
        rr = np.asarray([int(r[rerank_key]) for r in rows], dtype=np.float64)
        res["rerank_accuracy"] = float(rr.mean())
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--head-source", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="name=path")
    ap.add_argument("--gate-params", type=Path, default=None, help="JSON file with soft_gate.{alpha,beta}")
    args = ap.parse_args()

    head_names = [item.split("=", 1)[0] for item in args.ckpt]
    gate_alpha = gate_beta = None
    if "s1" in head_names and "s2" in head_names:
        if args.gate_params is None:
            raise ValueError("--gate-params is required when both s1 and s2 checkpoints are provided")
        gate_cfg = json.loads(args.gate_params.read_text(encoding="utf-8"))
        sg_cfg = gate_cfg.get("soft_gate", gate_cfg)
        gate_alpha = float(sg_cfg["alpha"])
        gate_beta = float(sg_cfg["beta"])
        if not (math.isfinite(gate_alpha) and math.isfinite(gate_beta)):
            raise ValueError(f"Non-finite soft_gate parameters in {args.gate_params}")
        print(f"LOADED_SOFT_GATE alpha={gate_alpha:.6f} beta={gate_beta:.6f} <- {args.gate_params}", flush=True)

    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.out_dir / "predictions.jsonl"

    manifest = [json.loads(l) for l in args.manifest.open(encoding="utf-8") if l.strip()]
    done_rows = {}
    if pred_path.exists():
        for l in pred_path.open(encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done_rows[r["id"]] = r
    todo = [r for r in manifest if r["id"] not in done_rows]
    print(f"MMSU_EVAL total={len(manifest)} done={len(done_rows)} todo={len(todo)}", flush=True)

    if todo:
        device = "cuda:0"
        heads = {}
        for item in args.ckpt:
            name, cpath = item.split("=", 1)
            heads[name] = load_head(args.head_source, Path(cpath), device)
            print(f"LOADED_HEAD {name} <- {cpath}", flush=True)

        audio_reader = AudioReader()
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="sdpa",
            enable_audio_output=False,
            local_files_only=True,
        ).eval().requires_grad_(False)
        model.disable_talker()
        thinker = model.thinker
        processor = Qwen2_5OmniProcessor.from_pretrained(args.model, local_files_only=True)
        tok = processor.tokenizer

        eos_cfg = thinker.generation_config.eos_token_id
        eos_ids = [eos_cfg] if isinstance(eos_cfg, int) else list(eos_cfg)
        primary_eos = eos_ids[0]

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
            return torch.cat([h.float(), selected, lp.topk(4, dim=-1).values, embs], dim=-1)

        def teacher_force(inputs, token_ids):
            ids = torch.tensor(token_ids, device=device, dtype=torch.long)
            state["mode"] = "candidate"
            state["start"] = inputs.input_ids.shape[1] - 1
            x = dict(inputs)
            x["input_ids"] = torch.cat([inputs.input_ids, ids[:-1][None]], dim=1)
            x["attention_mask"] = torch.cat([
                inputs.attention_mask,
                torch.ones((1, len(ids) - 1), device=device, dtype=inputs.attention_mask.dtype),
            ], dim=1)
            thinker.rope_deltas = None
            out = thinker(**x, use_cache=False, return_dict=True)
            b = pack_tokens(state["h"][0], out.logits[0], ids)
            del out
            return b

        def score_head(head, pred_b, cand_bs, audio_e, prompt_h, pred_idx):
            K = len(cand_bs)
            # Single prediction
            p_tok = pred_b.unsqueeze(0)
            p_tmask = torch.ones((1, p_tok.shape[1]), dtype=torch.bool, device=device)
            a_t = audio_e.unsqueeze(0)
            a_mask = torch.ones((1, a_t.shape[1]), dtype=torch.bool, device=device)
            ph_t = prompt_h.unsqueeze(0)
            ph_mask = torch.ones((1, ph_t.shape[1]), dtype=torch.bool, device=device)
            oi_p = torch.tensor([pred_idx if (pred_idx is not None and 0 <= pred_idx < 8) else 8], dtype=torch.long, device=device)
            _cap = {}
            def _sa_hook(mod, inp, out):
                _cap["fused"] = inp[0].detach()
                _cap["sscores"] = out.detach()
            _h = head.sentence_attention.register_forward_hook(_sa_hook)
            try:
                pred_logit = float(head(p_tok, p_tmask, a_t, a_mask, ph_t, ph_mask, oi_p)[0].item())
            finally:
                _h.remove()
            _g = head.last_audio_gate[0].float()
            _sw = _cap["sscores"][0, :, 0].float().softmax(dim=0)
            _f = _cap["fused"][0].float()
            _qn = float(_f[:, :192].norm(dim=-1).mean().item())
            _an = float(_f[:, 192:].norm(dim=-1).mean().item())
            _sw_qn = float((_sw * _f[:, :192].norm(dim=-1)).sum().item())
            _sw_an = float((_sw * _f[:, 192:].norm(dim=-1)).sum().item())
            _gstats = {
                "gate_mean": float(_g.mean().item()),
                "gate_attn": float((_sw * _g).sum().item()),
                "gate_std": float(_g.std().item()) if _g.numel() > 1 else 0.0,
                "gate_min": float(_g.min().item()),
                "gate_max": float(_g.max().item()),
                "ac_ratio": _an / (_qn + _an + 1e-8),
                "ac_ratio_attn": _sw_an / (_sw_qn + _sw_an + 1e-8),
            }

            # All K candidates batched
            max_len = max(cb.shape[0] for cb in cand_bs)
            c_tok = torch.zeros((K, max_len, TOKEN_DIM), dtype=torch.float32, device=device)
            c_tmask = torch.zeros((K, max_len), dtype=torch.bool, device=device)
            for ci, cb in enumerate(cand_bs):
                c_tok[ci, :cb.shape[0]] = cb
                c_tmask[ci, :cb.shape[0]] = True
            oi_c = torch.arange(K, dtype=torch.long, device=device)
            cand_logits = head(
                c_tok, c_tmask,
                a_t.expand(K, -1, -1), a_mask.expand(K, -1),
                ph_t.expand(K, -1, -1), ph_mask.expand(K, -1),
                oi_c,
            ).tolist()
            best_c = int(np.argmax(cand_logits))
            return float(1.0 / (1.0 + math.exp(-pred_logit))), best_c, pred_logit, cand_logits, _gstats

        t0 = time.monotonic()
        n_correct = 0
        n_matched = 0
        with pred_path.open("a", encoding="utf-8") as fout, torch.inference_mode():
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
                inputs = inputs.to(device).to(torch.bfloat16)

                class Stream:
                    def __init__(self):
                        self.first = True
                        self.ids, self.hs, self.logits = [], [], []
                    def put(self, val):
                        if self.first:
                            self.first = False
                            return
                        self.ids.append(int(val.reshape(-1)[0].item()))
                        self.hs.append(state["h"][0, 0].detach())
                        self.logits.append(state["logits"].detach())
                    def end(self):
                        pass

                stream = Stream()
                thinker.rope_deltas = None
                thinker.generate(
                    **inputs, max_new_tokens=16, do_sample=False, use_cache=True,
                    pad_token_id=primary_eos, streamer=stream,
                )
                gen_ids = stream.ids
                pred_b = pack_tokens(
                    torch.stack(stream.hs, dim=0),
                    torch.stack(stream.logits, dim=0),
                    torch.tensor(gen_ids, device=device, dtype=torch.long),
                )
                clean_ids = [t for t in gen_ids if t not in eos_ids]
                raw_pred = tok.decode(clean_ids, skip_special_tokens=True).strip()
                pred_idx, match_status = match_letter_prediction(raw_pred, row["choices"])
                gold_idx = int(row["gold_index"])
                gold_set = set(row.get("gold_indices") or [gold_idx])
                correct = bool(pred_idx is not None and pred_idx in gold_set)
                n_correct += int(correct)
                n_matched += int(match_status == "matched")

                h_all = state["prompt_h_all"]
                ids_list = inputs["input_ids"][0].tolist()
                start_idx = 0
                for pos in range(len(ids_list) - 1, -1, -1):
                    if ids_list[pos] == audio_token_id:
                        start_idx = pos + 1
                        if start_idx < len(ids_list) and ids_list[start_idx] == audio_eos_id:
                            start_idx += 1
                        break
                prompt_h = h_all[start_idx:].float()
                audio_e = state["audio"].float()
                if audio_e.ndim == 3:
                    audio_e = audio_e[0]

                cand_bs = []
                for ci in range(len(row["choices"])):
                    c_tids = tok.encode(LETTERS[ci], add_special_tokens=False) + [primary_eos]
                    cand_bs.append(teacher_force(inputs, c_tids))

                ftp_p = float(math.exp(float(pred_b[0, HIDDEN_DIM].item())))
                mean_p = float(math.exp(float(pred_b[:, HIDDEN_DIM].mean().item())))
                cand_first_lp = torch.tensor([float(cb[0, HIDDEN_DIM].item()) for cb in cand_bs])
                cand_sm = cand_first_lp.softmax(0)
                norm_p = float(cand_sm[pred_idx].item()) if pred_idx is not None else 0.0

                rec = {
                    "id": row["id"],
                    "category": row.get("category", row.get("task", "all")),
                    "task_name": row.get("task_name", row.get("task", "all")),
                    "gold_index": gold_idx,
                    "pred_index": pred_idx,
                    "match_status": match_status,
                    "correct": correct,
                    "ftp_p": ftp_p,
                    "mean_p": mean_p,
                    "norm_p": norm_p,
                }
                _cand_l, _pred_l = {}, {}
                for hname, hmod in heads.items():
                    conf, rr_idx, plog, clogs, gstats = score_head(hmod, pred_b, cand_bs, audio_e, prompt_h, pred_idx)
                    for gk, gv in gstats.items():
                        rec[f"{hname}_{gk}"] = gv
                    rec[f"{hname}_conf"] = conf
                    rec[f"{hname}_rerank_correct"] = int(rr_idx in gold_set)
                    rec[f"{hname}_cand_logits"] = clogs
                    _cand_l[hname] = clogs
                    _pred_l[hname] = plog
                if "s1" in _cand_l and "s2" in _cand_l:
                    _a, _b = gate_alpha, gate_beta
                    _sig = lambda x: 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x))))
                    _gp = _sig(_a * _pred_l["s1"] + _b)
                    rec["sg_conf"] = _sig((1.0 - _gp) * _pred_l["s1"] + _gp * _pred_l["s2"])
                    _sg_c = []
                    for z1c, z2c in zip(_cand_l["s1"], _cand_l["s2"]):
                        gc = _sig(_a * z1c + _b)
                        _sg_c.append((1.0 - gc) * z1c + gc * z2c)
                    rec["sg_cand_logits"] = _sg_c
                    rec["sg_rerank_correct"] = int(int(np.argmax(_sg_c)) in gold_set)

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_rows[row["id"]] = rec
                if idx % 250 == 0 or idx == len(todo):
                    fout.flush()
                    dt = time.monotonic() - t0
                    print(f"MMSU {idx}/{len(todo)} ({dt:.1f}s, {idx/max(dt,1e-3):.2f} q/s) base_acc={n_correct/idx:.4f} matched={n_matched/idx:.4f}", flush=True)

    all_rows = list(done_rows.values())
    summary = {"n": len(all_rows), "overall": {}, "by_category": {}}
    if gate_alpha is not None:
        summary["soft_gate_params"] = {"alpha": gate_alpha, "beta": gate_beta, "source": str(args.gate_params)}

    def eval_group(rows):
        out = {
            "ftp": compute_metrics(rows, "ftp_p"),
            "mean_p": compute_metrics(rows, "mean_p"),
            "norm_p": compute_metrics(rows, "norm_p"),
        }
        for hn in head_names:
            out[hn] = compute_metrics(rows, f"{hn}_conf", f"{hn}_rerank_correct")
        if rows and "sg_conf" in rows[0]:
            out["softgate"] = compute_metrics(rows, "sg_conf", "sg_rerank_correct")
        return out

    summary["overall"] = eval_group(all_rows)
    by_cat = defaultdict(list)
    for r in all_rows:
        by_cat[r["category"]].append(r)
    for cat, crows in sorted(by_cat.items()):
        summary["by_category"][cat] = eval_group(crows)

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("MMSU_EVAL_COMPLETE", json.dumps(summary["overall"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
