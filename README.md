## The Audio Encoder Helps Detect When the Decoder Gets It Wrong
Training, evaluation, and analysis scripts for the paper.

## Environment and scope

Replace /path/to/scratch, /path/to/workspace and /path/to/deployment with local paths. Configure the scheduler account locally. The launchers assume the original experiment directory layout and external dependencies, including cluster.env, the QA feature extraction and audio reader modules, and the ASR model utilities. Review output paths before running launchers that remove earlier results. The optional transfer utility requires an explicit destination and uses SSH port 22.

Dataset manifests, split lists and per-example predictions are not bundled. For two-stage QA evaluation, pass the corresponding model's gate JSON with `--gate-params`. The paired bootstrap helper computes a single paired AUROC difference. The full cross-condition difference-in-gains analysis is not included.

## Directory Structure

- `checkpoints/`: Pretrained Qwen2.5-Omni-3B confidence head checkpoints (`Stage 1`, `Stage 2`, `Linear Probe`), independent Qwen letter embeddings (`qwen_letter_transformer_embs.pt`), and fitted SoftGate parameters (`selective_gate_params.json`).
- `DATASET_SOURCES.md`: Data provenance and download notes for all training and evaluation benchmarks.
- `qa_qwen25_omni/`: Main Qwen2.5-Omni-3B Audio QA pipeline (Tables 1, 3, and Appendix Stage-wise Fusion).
  - Heads: `head_abcd_letter_ctx.py` (Full $H+L+A+E$), `head_linear_probe.py` (Linear Probe of $H$).
  - Feature extraction & manifests: `extract_abcd_e2e.py`, `extract_letter_transformer_embs.py`, `build_mmsu_speech_mcqs.py`, `build_qs_manifests.py`.
  - Training & calibration: `train_3dom_s1.py` (Stage 1), `train_s2_calib.py` (Stage 2 BCE+Brier), `fit_selective_gate.py` (SoftGate), `fit_ftp_temperature_scaling.py` (FTP+TS).
  - Evaluation & SpecAugment corruption: `eval_bench_e2e.py`, `eval_softgate_rerank_novis.py`, `make_sa_param.py`, `make_mmsu_sa.py`, and Slurm launchers in `scripts/`.
- `qa_ablations/`: Causal ablations, capacity control, acoustic gate probing, and statistical analyses (Tables 4, 5, 6, Figure 3, and Appendix Bootstrap/DiG).
  - `hle_no_audio/`: No-acoustic estimator ($H+L+E$) training, SoftGate fitting, and MMSU/MMAU evaluation.
  - `audio_only/`: Acoustic-only estimator ($A$) training, SoftGate fitting, and MMSU/MMAU evaluation.
  - `shuffled_a/`: Parameter- and architecture-matched control (`Full + Shuffled A`, 994,531 params) trained with cross-question cyclically shifted $A$ and evaluated with mismatched $A$ (`eval_mismatched_a.py`).
  - `gate_probe/`: Acoustic gate activation logging under SpecAugment corruption (`eval_gate_probe.py`, Figure 3).
  - `analysis/`: Paired bootstrap 95% CIs (`paired_bootstrap_mmsu.py`), and selective error detection / AURC (`error_detection_mmsu.py`).
- `qa_additional_backbones/`: Additional Audio QA backbones (Appendix Tables 7 & 8).
  - `af3/`: Audio Flamingo 3 extraction, training, SoftGate, and linear probe evaluation.
  - `salmonn2/`: SALMONN-2-8B extraction and benchmark summarization.
  - `qwen3_omni_30b/`: Qwen3-Omni-30B extraction and MMSU subset summarization.
  - `qa_rerank/`: Audio QA candidate reranking evaluation.
- `asr_calibration/`: Bilingual ASR confidence estimation, reranking, and LibriSpeech MUSAN SNR robustness (Tables 1, 7, 8, and Figure 1).
  - `qwen25_omni_asr/`: Qwen2.5-Omni-3B ASR calibration (`head_asr_text_ctx.py`, `asr_20k/train_eval_20k.py`) and LibriSpeech `test-clean` + MUSAN SNR evaluation (`librispeech_musan_snr_20261209/`).
  - `asr_rerank/`: Candidate reranking on ASD460 and SAP across backbones.

## Paper Table / Figure to Code Map

| Paper Item | Description | Primary Code |
| :--- | :--- | :--- |
| **Figure 1** | LibriSpeech `test-clean` ASR confidence under MUSAN SNR | `asr_calibration/qwen25_omni_asr/librispeech_musan_snr_20261209/` |
| **Table 1** | Main Qwen2.5-Omni-3B QA & ASR results | `qa_qwen25_omni/`, `asr_calibration/qwen25_omni_asr/` |
| **Table 3** | MMSU & MMAU Perception/Extraction vs. Reasoning (Clean & Severe) | `qa_qwen25_omni/eval_bench_e2e.py`, `make_mmsu_sa.py`, `make_sa_param.py` |
| **Table 4** | Acoustic embedding ablation ($A$, $H+L+E$, $H+L+A+E$) | `qa_ablations/audio_only/`, `qa_ablations/hle_no_audio/` |
| **Table 5** | Capacity- & alignment-controlled ablation (`Full + Shuffled A`) | `qa_ablations/shuffled_a/` |
| **Table 6** | Selective error detection on MMSU-Perception | `qa_ablations/analysis/error_detection_mmsu.py` |
| **Figure 3** | Acoustic gate dynamics under SpecAugment | `qa_ablations/gate_probe/eval_gate_probe.py` |
| **App. Tables 7 & 8** | AF3, SALMONN-2-8B, Qwen3-Omni-30B & Reranking | `qa_additional_backbones/`, `asr_calibration/` |
| **App. Stage Fusion & Bootstrap** | Stage 1/2/SoftGate ablation, Paired Bootstrap | `qa_qwen25_omni/fit_selective_gate.py`, `qa_ablations/analysis/paired_bootstrap_mmsu.py` |

