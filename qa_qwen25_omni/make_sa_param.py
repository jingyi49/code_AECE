"""Apply standard SpecAugment (N_t, T, N_f, F) in Qwen2.5-Omni's native 128-mel x 10ms (hop=160 @ 16kHz) space
via STFT -> exact Mel-edge frequency masking + 10ms time masking -> iSTFT.
Usage: python make_sa_param.py <N_t> <T> <N_f> <F> <out_dir>
"""
import json
import math
import random
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "/path/to/scratch/audiomcq_attention_cem_20261123")
from prepare_data import AudioReader

N_T, T_MAX, N_F, F_MAX = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
OUT_DIR = Path(sys.argv[5])
WAV_DIR = OUT_DIR / "wavs"
WAV_DIR.mkdir(parents=True, exist_ok=True)

IN_MAN = Path("/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/official_eval/mmau_1000.manifest.jsonl")

# Precompute 128-mel bin edges mapped to 257-bin STFT (n_fft=512, sr=16000)
SR = 16000
N_FFT = 512
HOP = 160
WIN = 400
N_MELS = 128


def hz_to_mel(hz):
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


mel_lo, mel_hi = hz_to_mel(0.0), hz_to_mel(SR / 2.0)
mel_edges_hz = [mel_to_hz(mel_lo + (mel_hi - mel_lo) * i / N_MELS) for i in range(N_MELS + 1)]
stft_bins = [int(round(hz / (SR / N_FFT))) for hz in mel_edges_hz]


def apply_specaug(wav: np.ndarray, rng: random.Random) -> np.ndarray:
    x = torch.from_numpy(wav.astype(np.float32))
    if x.numel() < N_FFT:
        return wav
    window = torch.hann_window(WIN)
    spec = torch.stft(x, n_fft=N_FFT, hop_length=HOP, win_length=WIN, window=window, return_complex=True)
    F_bins, T_frames = spec.shape
    mask = torch.ones((F_bins, T_frames), dtype=torch.float32)

    # Time masking: N_t masks, each width ~ Uniform(0, min(T_MAX, T_frames))
    for _ in range(N_T):
        w = rng.randint(0, min(T_MAX, T_frames))
        if w > 0:
            t0 = rng.randint(0, max(0, T_frames - w))
            mask[:, t0:t0 + w] = 0.0

    # Frequency masking: N_f masks in 128-mel space, each width ~ Uniform(0, F_MAX)
    for _ in range(N_F):
        w = rng.randint(0, min(F_MAX, N_MELS))
        if w > 0:
            f0 = rng.randint(0, N_MELS - w)
            k0 = max(0, min(F_bins - 1, stft_bins[f0]))
            k1 = max(k0 + 1, min(F_bins, stft_bins[f0 + w]))
            mask[k0:k1, :] = 0.0

    y = torch.istft(spec * mask, n_fft=N_FFT, hop_length=HOP, win_length=WIN, window=window, length=x.numel())
    return y.numpy().astype(np.float32)


def main():
    rng = random.Random(42)
    reader = AudioReader()
    rows = [json.loads(l) for l in IN_MAN.open(encoding="utf-8") if l.strip()]
    out_rows = []
    for idx, r in enumerate(rows):
        wav, sr = reader.load(r, target_sr=SR)
        out_wav = WAV_DIR / f"mmau_{idx:04d}.wav"
        sf.write(str(out_wav), apply_specaug(wav, rng), SR)
        nr = dict(r)
        nr["audio_ref"] = {"kind": "file", "path": str(out_wav)}
        out_rows.append(nr)
    out_man = OUT_DIR / "manifest.jsonl"
    out_man.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    print(f"SA_READY ({N_T},{T_MAX},{N_F},{F_MAX}): {len(out_rows)} -> {out_man}", flush=True)


if __name__ == "__main__":
    main()
