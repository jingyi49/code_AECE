# Finalized Dataset Manifests & Download Sources (for AutoDL)

All finalized training, validation, and benchmark JSONL manifests + exact download provenance.

## 1. Training Set (`126,793` total questions, `30% : 35% : 35%` 3-domain balance)

| Domain | Mix Ratio | Train Size | Val Size | Manifest Files | Exact Source / HuggingFace Repo |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **General Audio / Sound / Music / Reasoning (`open38k`)** | `30%` | `34,887` | `3,000` | `open38k.train.jsonl`<br>`train35k.allowlist.txt`<br>`val3k.allowlist.txt` | Built from AudioMCQ (`SpeechCraft`, `CompA-R`, `AudioCaps`, `Clotho`, `TACOS`), Open30k (`AudioSkills-XL`, `AF-Think`, `AVQA`, `MusicBench`), and `ClothoAQA` / `AVQA` / `MusicBench`. See `open38k.train.jsonl` `task` & `audio_ref` fields for per-item origin. |
| **MMSU-Aligned Speech (`mmsu_speech`, 5 HF datasets)** | `35%` | `18,000` | `1,500` | `mmsu_speech_train_18000.manifest.jsonl`<br>`mmsu_speech_val_1500.manifest.jsonl`<br>`build_mmsu_speech_mcqs.py` | 1. **SLURP** (`3,600` tr / `300` val): `https://huggingface.co/datasets/marcel-gohsen/slurp` (`main`: `data/train-00000-of-00006.parquet`, `data/train-00001-of-00006.parquet`, `data/devel-00000-of-00001.parquet`)<br>2. **CREMA-D** (`3,600` tr / `300` val): `https://huggingface.co/datasets/mteb/crema-d` (`main`: `data/train-00000-of-00002.parquet`, `data/train-00001-of-00002.parquet`)<br>3. **VocalSound** (`3,000` tr / `250` val): `https://huggingface.co/datasets/maoxx241/audio_vocalsound_16k_subset` (`refs/convert/parquet`: `default/train/0000.parquet`, `default/train/0001.parquet`)<br>4. **CommonVoice-17 (Accent / Gender / Age / Continuation)** (`6,900` tr / `550` val): `https://huggingface.co/datasets/saeedzou/common-voice-17-en-age-gender-accent` (`main`: `data/train-00000-of-00049.parquet` .. `train-00002-of-00049.parquet`)<br>5. **Expresso** (`900` tr / `100` val): `https://huggingface.co/datasets/ylacombe/expresso` (`main`: `read/train-00000-of-00012.parquet`, `read/train-00001-of-00012.parquet`) |
| **QualiSpeech (Full 7-Aspect Speech Quality)** | `35%` | `73,906`<br>*(10,558×7)* | `3,500` strat.<br>*(15,169 full)* | `qs_train_73906.manifest.jsonl`<br>`qs_val_15169.manifest.jsonl`<br>`qs_val_3500.allowlist.txt`<br>`build_qs_manifests.py` | `https://huggingface.co/datasets/tsinghua-ee/QualiSpeech` (exact commit `e05398e8793244c8b9475af8021ffcabb6147907`, which includes `data/train_wav.zip`, `data/val.zip`, `data/test.zip`, `train.csv`, `val.csv`, `test.csv`) |

---

## 2. Official Test Benchmarks

| Benchmark | Size | Manifest File | Exact Source |
| :--- | :---: | :--- | :--- |
| **MMAU-test-mini** | `1,000` | `mmau_1000.manifest.jsonl` | `https://huggingface.co/datasets/sakshi113/MMAU-test-mini` (`mmau-test-mini.json` + audio) |
| **MMSU** | `4,996` *(5,000 − 4)* | `mmsu_5000.manifest.jsonl` | `https://huggingface.co/datasets/ddwang2000/MMSU` (`data/train-00000..00002-of-00003.parquet`); excludes 4 Reasoning items whose `answer_gt` does not match any of `choice_a`–`choice_d` (see note below) |
| **QualiSpeech-test** | `12,964` *(1,852×7)* | `qualispeech_12964.manifest.jsonl` | `https://huggingface.co/datasets/tsinghua-ee/QualiSpeech` (commit `e05398e8793244c8b9475af8021ffcabb6147907`, `test.csv` + `data/test.zip`) |
| **MCR-Bench AQA** | `4,000` *(1,000×4)* | `mcr_aqa_{neutral,faithful,adversarial,irrelevant}.manifest.jsonl` | Google Drive: `https://drive.google.com/file/d/1nXJCx8Neqdm0WMfe9Uq6sX2bvk_3FWUG/view` (`gdown 1nXJCx8Neqdm0WMfe9Uq6sX2bvk_3FWUG`) |

> **Note on MMSU (`4,996` valid questions = `2,580` Perception + `2,416` Reasoning):** Four Reasoning questions in the original 5,000-question MMSU release are excluded from evaluation because their ground-truth `answer_gt` string does not match any of the four listed options (`choice_a`–`choice_d`):
> 1. `stress_based_reasoning_ad6bdb44-58c4-43bf-bad3-a63d7d17028a` (`stress_based_reasoning`, `answer_gt`: `"It emphasizes the recommendation"`)
> 2. `stress_based_reasoning_b81cd3d3-00c4-47c4-a946-e30aec355015` (`stress_based_reasoning`, `answer_gt`: `"The act of completion is emphasized"`)
> 3. `stress_based_reasoning_b64d5976-8dcd-4f7d-8411-9bbe90a51667` (`stress_based_reasoning`, `answer_gt`: `"Expressing certainty about the situation"`)
> 4. `dialogue_reasoning_1855b758-b438-43e4-8581-6d53580c4c7b` (`dialogue_reasoning`, `answer_gt`: `"Martial arts dojo"`)

---

## 3. Quick Download on AutoDL

Run `bash download_on_autodl.sh /path/to/workspace/datasets` (set `HF_ENDPOINT=https://hf-mirror.com` on AutoDL mainland China servers for fast downloads!).
