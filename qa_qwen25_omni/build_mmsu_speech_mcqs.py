"""Build ~18,000 train + ~1,500 val diverse ABCD MCQs from 5 MMSU-aligned speech datasets:
1. SLURP (spoken intent detection)
2. CREMA-D (speech emotion recognition)
3. VocalSound (non-verbal vocalization detection)
4. CommonVoice-17 (accent, gender, age, spoken continuation reasoning)
5. Expresso (speaking style / intonation / emphasis)
"""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path("/path/to/scratch/mmsu_speech_train_data")
PQ_DIR = ROOT / "parquets"
AUDIO_DIR = ROOT / "audio"
OUT_DIR = Path("/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

rng = random.Random(20261201)


def save_audio_bytes(audio_obj: dict, subdir: str, stem: str) -> str | None:
    if not isinstance(audio_obj, dict):
        return None
    raw = audio_obj.get("bytes")
    if not raw:
        return None
    orig_path = str(audio_obj.get("path") or "")
    ext = Path(orig_path).suffix.lower()
    if ext not in (".wav", ".flac", ".mp3", ".ogg", ".m4a"):
        ext = ".wav"
    d = AUDIO_DIR / subdir
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{stem}{ext}"
    if not out.exists() or out.stat().st_size == 0:
        out.write_bytes(raw)
    return str(out)


def make_mcq(rid: str, task: str, category: str, split: str, group: str,
             question: str, gold_choice: str, distractors: list[str], audio_path: str) -> dict:
    choices = [gold_choice] + distractors
    rng.shuffle(choices)
    gold_idx = choices.index(gold_choice)
    return {
        "id": rid,
        "task": task,
        "category": category,
        "task_name": task,
        "split": split,
        "source_group": group,
        "question": question,
        "choices": choices,
        "answer": gold_choice,
        "gold_index": gold_idx,
        "gold_indices": [gold_idx],
        "audio_ref": {"kind": "file", "path": audio_path},
    }


def human_intent(intent: str) -> str:
    s = intent.replace("_", " ").strip()
    return s[0].upper() + s[1:] if s else s


def build_slurp(train_rows, val_rows):
    q_templates = [
        "What is the primary intent of the speaker in this audio?",
        "Which user intent best matches what the speaker is asking for?",
        "Based on the spoken utterance, what action or intent is the speaker expressing?",
        "Identify the speaker's intent from the following options.",
        "What task is the speaker trying to accomplish in the recording?",
        "Which of the following intents describes the speaker's request?",
    ]
    # Use train parquets for train, devel parquet for val (zero overlap!)
    all_intents = set()
    tr_cands, va_cands = [], []
    for pf in sorted((PQ_DIR / "slurp").glob("*.parquet")):
        is_dev = "devel" in pf.name
        t = pq.read_table(pf, columns=["id", "intent", "audio"])
        ids = t["id"].to_pylist()
        intents = t["intent"].to_pylist()
        audios = t["audio"].to_pylist()
        for rid, intent, aud in zip(ids, intents, audios):
            if not intent or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            hi = human_intent(str(intent))
            all_intents.add(hi)
            rec = (str(rid), hi, aud)
            if is_dev:
                va_cands.append(rec)
            else:
                tr_cands.append(rec)
    all_intents = sorted(all_intents)
    rng.shuffle(tr_cands)
    rng.shuffle(va_cands)
    for split, cands, limit, out_list in [
        ("train", tr_cands, 3600, train_rows),
        ("val", va_cands, 300, val_rows),
    ]:
        count = 0
        for rid, hi, aud in cands:
            if count >= limit:
                break
            ap = save_audio_bytes(aud, "slurp", f"{split}_{rid}_{count}")
            if not ap:
                continue
            pool = [x for x in all_intents if x != hi]
            dists = rng.sample(pool, 3)
            out_list.append(make_mcq(
                f"mmsusp_slurp_{split}_{rid}_{count}", "slurp_intent", "Reasoning", split,
                f"SLURP:{split}:{rid}", rng.choice(q_templates), hi, dists, ap,
            ))
            count += 1
    print(f"SLURP built: train={sum(1 for r in train_rows if r['task']=='slurp_intent')} val={sum(1 for r in val_rows if r['task']=='slurp_intent')}", flush=True)


def build_cremad(train_rows, val_rows):
    names = ["Anger", "Disgust", "Fear", "Happy", "Neutral", "Sad"]
    q_templates = [
        "What emotion is the speaker expressing in this audio clip?",
        "Which emotional state best describes the speaker's voice?",
        "How does the speaker sound emotionally in the recording?",
        "Identify the primary emotion conveyed by the speaker.",
        "What is the speaker's emotional tone in this utterance?",
        "Based on the speaker's vocal expression, which emotion is conveyed?",
    ]
    by_label = defaultdict(list)
    idx_global = 0
    for pf in sorted((PQ_DIR / "cremad").glob("*.parquet")):
        t = pq.read_table(pf, columns=["audio", "label"])
        audios = t["audio"].to_pylist()
        labels = t["label"].to_pylist()
        for aud, lab in zip(audios, labels):
            if lab is None or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            by_label[int(lab)].append((idx_global, aud))
            idx_global += 1
    # Balanced across all 6 emotions: 600 train + 50 val per emotion = 3600 train + 300 val
    for lab, items in sorted(by_label.items()):
        rng.shuffle(items)
        va_items = items[:50]
        tr_items = items[50:650]
        gold = names[lab]
        pool = [x for x in names if x != gold]
        for split, subset, out_list in [("train", tr_items, train_rows), ("val", va_items, val_rows)]:
            for gid, aud in subset:
                ap = save_audio_bytes(aud, "cremad", f"{gid}")
                if not ap:
                    continue
                dists = rng.sample(pool, 3)
                out_list.append(make_mcq(
                    f"mmsusp_cremad_{split}_{gid}", "cremad_emotion", "Perception", split,
                    f"CREMAD:{gid}", rng.choice(q_templates), gold, dists, ap,
                ))
    print(f"CREMA-D built: train={sum(1 for r in train_rows if r['task']=='cremad_emotion')} val={sum(1 for r in val_rows if r['task']=='cremad_emotion')}", flush=True)


def build_vocalsound(train_rows, val_rows):
    label_map = {
        "cough": "Coughing",
        "laughter": "Laughter",
        "sigh": "Sighing",
        "sneeze": "Sneezing",
        "sniff": "Sniffing",
        "throatclearing": "Throat clearing",
    }
    all_labels = sorted(label_map.values())
    q_templates = [
        "What non-verbal human vocal sound is heard in this audio?",
        "Which vocalization does the person produce in the recording?",
        "Identify the human non-speech sound present in the audio clip.",
        "What kind of vocal sound can be heard in this clip?",
        "Which of the following human sounds occurs in the audio?",
        "Listen carefully: what non-verbal vocal sound is made by the speaker?",
    ]
    by_spk = defaultdict(list)
    for pf in sorted((PQ_DIR / "vocalsound").glob("*.parquet")):
        t = pq.read_table(pf, columns=["audio"])
        for aud in t["audio"].to_pylist():
            if not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            fname = Path(str(aud.get("path") or "")).stem.lower()
            parts = fname.split("_")
            if len(parts) < 3 or parts[-1] not in label_map:
                continue
            spk = parts[0]
            by_spk[spk].append((fname, label_map[parts[-1]], aud))
    spks = sorted(by_spk.keys())
    rng.shuffle(spks)
    n_val_spks = max(1, int(0.08 * len(spks)))
    val_spks = set(spks[:n_val_spks])
    tr_items, va_items = [], []
    for spk, items in by_spk.items():
        (va_items if spk in val_spks else tr_items).extend([(spk, *it) for it in items])
    rng.shuffle(tr_items)
    rng.shuffle(va_items)
    for split, subset, limit, out_list in [("train", tr_items, 3000, train_rows), ("val", va_items, 250, val_rows)]:
        cnt = 0
        for spk, fname, gold, aud in subset:
            if cnt >= limit:
                break
            ap = save_audio_bytes(aud, "vocalsound", f"{fname}")
            if not ap:
                continue
            dists = rng.sample([x for x in all_labels if x != gold], 3)
            out_list.append(make_mcq(
                f"mmsusp_vs_{split}_{fname}_{cnt}", "vocalsound_nonverbal", "Perception", split,
                f"VocalSound:{spk}", rng.choice(q_templates), gold, dists, ap,
            ))
            cnt += 1
    print(f"VocalSound built: train={sum(1 for r in train_rows if r['task']=='vocalsound_nonverbal')} val={sum(1 for r in val_rows if r['task']=='vocalsound_nonverbal')}", flush=True)


def build_cv17(train_rows, val_rows):
    top_accents = {
        "United States English": "United States English",
        "India and South Asia (India, Pakistan, Sri Lanka)": "Indian / South Asian English",
        "England English": "British (England) English",
        "Canadian English": "Canadian English",
        "German English,Non native speaker": "German-accented English",
        "Australian English": "Australian English",
        "Southern African (South Africa, Zimbabwe, Namibia)": "Southern African English",
        "Scottish English": "Scottish English",
        "New Zealand English": "New Zealand English",
        "Irish English": "Irish English",
        "Northern Irish": "Northern Irish English",
        "Filipino": "Filipino English",
    }
    age_map = {
        "teens": "Teenager (under 20)",
        "twenties": "Twenties (20-29)",
        "thirties": "Thirties (30-39)",
        "fourties": "Forties (40-49)",
        "fifties": "Fifties (50-59)",
        "sixties": "Sixties or older (60+)",
        "seventies": "Sixties or older (60+)",
        "eighties": "Sixties or older (60+)",
        "nineties": "Sixties or older (60+)",
    }
    gender_map = {"male_masculine": "Male", "female_feminine": "Female"}
    all_accents = sorted(set(top_accents.values()))
    all_ages = sorted(set(age_map.values()))

    q_acc = [
        "Which English accent does the speaker have in this audio?",
        "Identify the regional accent of the speaker.",
        "What accent is most prominent in the speaker's voice?",
        "Based on the pronunciation and accent, where is the speaker's English variety from?",
        "Which of the following accents best matches the speaker?",
    ]
    q_gen = [
        "What is the gender of the speaker in this recording?",
        "Is the speaker in the audio male or female?",
        "Based on the voice characteristics, identify the speaker's gender.",
        "Which gender best describes the speaker?",
    ]
    q_age = [
        "What age group does the speaker most likely belong to?",
        "Estimate the speaker's age range based on their voice.",
        "Which age bracket best describes the speaker in this audio?",
        "How old does the speaker sound in this recording?",
    ]
    q_cont = [
        "Which of the following is the most natural continuation of what the speaker just said?",
        "Based on the spoken statement, which sentence best continues the topic?",
        "What is the most plausible follow-up sentence to the speaker's utterance?",
        "Choose the option that logically continues what the speaker mentioned in the audio.",
    ]

    by_client = defaultdict(list)
    all_conts = []
    idx_g = 0
    for pf in sorted((PQ_DIR / "cv17").glob("*.parquet")):
        t = pq.read_table(pf, columns=["client_id", "age", "gender", "accent", "continuation", "audio"])
        cids = t["client_id"].to_pylist()
        ages = t["age"].to_pylist()
        gens = t["gender"].to_pylist()
        accs = t["accent"].to_pylist()
        conts = t["continuation"].to_pylist()
        audios = t["audio"].to_pylist()
        for cid, age, gen, acc, cont, aud in zip(cids, ages, gens, accs, conts, audios):
            if not cid or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            by_client[str(cid)].append((idx_g, age, gen, acc, cont, aud))
            if cont and len(str(cont).strip()) > 25:
                all_conts.append(str(cont).strip())
            idx_g += 1

    clients = sorted(by_client.keys())
    rng.shuffle(clients)
    n_val_c = max(1, int(0.08 * len(clients)))
    val_clients = set(clients[:n_val_c])

    tr_pool, va_pool = [], []
    for cid, items in by_client.items():
        # Cap per-speaker items to maximize speaker diversity!
        rng.shuffle(items)
        kept = items[:6]
        (va_pool if cid in val_clients else tr_pool).extend([(cid, *it) for it in kept])
    rng.shuffle(tr_pool)
    rng.shuffle(va_pool)

    for split, pool, limits, out_list in [
        ("train", tr_pool, {"acc": 2400, "gen": 1500, "age": 1500, "cont": 1500}, train_rows),
        ("val", va_pool, {"acc": 200, "gen": 150, "age": 100, "cont": 100}, val_rows),
    ]:
        counts = {"acc": 0, "gen": 0, "age": 0, "cont": 0}
        gen_bal = {"Male": 0, "Female": 0}
        for cid, gid, age, gen, acc, cont, aud in pool:
            if all(counts[k] >= limits[k] for k in counts):
                break
            # Assign each utterance to at most 1 task (highest need first)
            chosen_task = None
            if counts["acc"] < limits["acc"] and acc in top_accents:
                chosen_task = "acc"
            elif counts["gen"] < limits["gen"] and gen in gender_map:
                gname = gender_map[gen]
                if gen_bal[gname] < limits["gen"] // 2:
                    chosen_task = "gen"
            if chosen_task is None and counts["age"] < limits["age"] and age in age_map:
                chosen_task = "age"
            if chosen_task is None and counts["cont"] < limits["cont"] and cont and len(str(cont).strip()) > 25:
                chosen_task = "cont"
            if chosen_task is None:
                continue

            ap = save_audio_bytes(aud, "cv17", f"{gid}")
            if not ap:
                continue
            grp = f"CV17:{cid[:16]}"
            if chosen_task == "acc":
                gold = top_accents[acc]
                dists = rng.sample([x for x in all_accents if x != gold], 3)
                out_list.append(make_mcq(f"mmsusp_cv17acc_{split}_{gid}", "cv17_accent", "Perception", split, grp, rng.choice(q_acc), gold, dists, ap))
            elif chosen_task == "gen":
                gold = gender_map[gen]
                gen_bal[gold] += 1
                dists = ["Female" if gold == "Male" else "Male"]
                out_list.append(make_mcq(f"mmsusp_cv17gen_{split}_{gid}", "cv17_gender", "Perception", split, grp, rng.choice(q_gen), gold, dists, ap))
            elif chosen_task == "age":
                gold = age_map[age]
                dists = rng.sample([x for x in all_ages if x != gold], 3)
                out_list.append(make_mcq(f"mmsusp_cv17age_{split}_{gid}", "cv17_age", "Perception", split, grp, rng.choice(q_age), gold, dists, ap))
            elif chosen_task == "cont":
                gold = str(cont).strip()
                dists = []
                while len(dists) < 3:
                    cand = rng.choice(all_conts)
                    if cand != gold and cand not in dists:
                        dists.append(cand)
                out_list.append(make_mcq(f"mmsusp_cv17cont_{split}_{gid}", "cv17_continuation", "Reasoning", split, grp, rng.choice(q_cont), gold, dists, ap))
            counts[chosen_task] += 1
        print(f"CV17 {split} built: {counts} gen_bal={gen_bal}", flush=True)


def build_expresso(train_rows, val_rows):
    style_map = {
        "confused": "Confused",
        "default": "Neutral / default",
        "emphasis": "Emphasized / stressed",
        "happy": "Happy",
        "sad": "Sad",
        "whisper": "Whispering",
        "laughing": "Laughing",
        "enunciated": "Enunciated / clear",
    }
    q_templates = [
        "What speaking style or vocal tone is used by the speaker in this audio?",
        "How would you describe the speaker's intonation and delivery style?",
        "Which speaking style best characterizes this utterance?",
        "Identify the vocal expression or style used by the speaker.",
        "Based on the speaker's prosody, which style is demonstrated?",
    ]
    items = []
    seen_styles = set()
    for pf in sorted((PQ_DIR / "expresso").glob("*.parquet")):
        t = pq.read_table(pf, columns=["id", "speaker_id", "style", "audio"])
        for rid, spk, st, aud in zip(t["id"].to_pylist(), t["speaker_id"].to_pylist(), t["style"].to_pylist(), t["audio"].to_pylist()):
            if st not in style_map or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            gold = style_map[st]
            seen_styles.add(gold)
            items.append((str(rid), str(spk), gold, aud))
    all_styles = sorted(seen_styles)
    if len(all_styles) < 4:
        all_styles = sorted(set(all_styles) | {"Happy", "Sad", "Whispering", "Angry"})
    rng.shuffle(items)
    va_items = items[:100]
    tr_items = items[100:1000]
    for split, subset, out_list in [("train", tr_items, train_rows), ("val", va_items, val_rows)]:
        for rid, spk, gold, aud in subset:
            ap = save_audio_bytes(aud, "expresso", f"{rid}")
            if not ap:
                continue
            dists = rng.sample([x for x in all_styles if x != gold], 3)
            out_list.append(make_mcq(
                f"mmsusp_exp_{split}_{rid}", "expresso_style", "Perception", split,
                f"Expresso:{spk}:{rid}", rng.choice(q_templates), gold, dists, ap,
            ))
    print(f"Expresso built: train={sum(1 for r in train_rows if r['task']=='expresso_style')} val={sum(1 for r in val_rows if r['task']=='expresso_style')}", flush=True)


def main():
    train_rows, val_rows = [], []
    build_slurp(train_rows, val_rows)
    build_cremad(train_rows, val_rows)
    build_vocalsound(train_rows, val_rows)
    build_cv17(train_rows, val_rows)
    build_expresso(train_rows, val_rows)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    tr_path = OUT_DIR / f"mmsu_speech_train_{len(train_rows)}.manifest.jsonl"
    va_path = OUT_DIR / f"mmsu_speech_val_{len(val_rows)}.manifest.jsonl"
    with tr_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with va_path.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"ALL_DONE train={len(train_rows)} -> {tr_path} | val={len(val_rows)} -> {va_path}", flush=True)


if __name__ == "__main__":
    main()
