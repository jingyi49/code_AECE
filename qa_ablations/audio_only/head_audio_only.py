"""Acoustic-Only Ablation (A only): Audio Encoder Embeddings ONLY (no H, no L, no E).
Mirrors the acoustic encoder projection, depthwise Conv1d, attentive pooling, and MLP output
of head_abcd_letter_ctx.py while removing prompt_h (H), logp (L), and letter embedding (E).
"""
import math
from pathlib import Path
import torch
from torch import nn

HIDDEN_DIM = 2048
AUDIO_DIM = 2048
TOKEN_FEATURE_DIM = 4101
MAX_OPTIONS = 8
LETTER_EMBS_PATH = Path("/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/qwen_letter_transformer_embs.pt")

USE_AUDIO = True
USE_PROB = False
USE_TEXT = False
USE_TOP4 = False


class AttentionAudioHead(nn.Module):
    def __init__(self, selected_train=None, num_heads: int = 4, attention_dropout: float = 0.2):
        super().__init__()
        if selected_train is None:
            selected_train = torch.zeros(2, 1)

        self.num_heads = num_heads
        self.attention_dropout = max(attention_dropout, 0.2)

        self.register_buffer("selected_mean", selected_train.mean())
        self.register_buffer("selected_std", selected_train.std().clamp_min(1e-6))
        self.register_buffer("top4_mean", torch.zeros(4))
        self.register_buffer("top4_std", torch.ones(4))

        # Acoustic-only branch (mirrors head_abcd_letter_ctx.py audio_norm + audio_value + audio_conv)
        self.audio_norm = nn.Sequential(nn.LayerNorm(AUDIO_DIM), nn.Dropout(0.3))
        self.audio_value = nn.Linear(AUDIO_DIM, 128)
        self.audio_conv = nn.Conv1d(128, 128, kernel_size=5, padding=2, groups=128)

        # Compatibility attribute for load_head check; actual acoustic pooled dim is 128
        self.pooling_dim = 320
        self.frame_attention = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    @staticmethod
    def _sinusoidal_position(length: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        positions = torch.arange(length, device=device, dtype=dtype)[:, None]
        freqs = torch.exp(torch.arange(0, width, 2, device=device, dtype=dtype) * (-math.log(10000.0) / width))
        angles = positions * freqs[None, :]
        pe = torch.zeros((length, width), device=device, dtype=dtype)
        pe[:, 0::2] = angles.sin()
        pe[:, 1::2] = angles.cos()
        return pe

    def forward(self, token, token_mask, audio, audio_mask, prompt_h, prompt_mask, option_idx):
        norm_audio = self.audio_norm(audio)
        v = self.audio_value(norm_audio).masked_fill(~audio_mask[..., None], 0.0)
        v = v + self.audio_conv(v.transpose(1, 2)).transpose(1, 2)
        v = v + self._sinusoidal_position(v.shape[1], 128, v.device, v.dtype)[None, :, :]
        v = v.masked_fill(~audio_mask[..., None], 0.0)

        scores = self.frame_attention(v).squeeze(-1)
        scores = scores.masked_fill(~audio_mask, torch.finfo(scores.dtype).min)
        weights = nn.functional.dropout(scores.softmax(dim=-1), p=self.attention_dropout, training=self.training)
        pooled = torch.einsum("bt,btd->bd", weights, v)
        return self.output(pooled).squeeze(-1)
