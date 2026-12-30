"""Regularized Prompt-Hidden-Only + Independent Qwen Text-Transformer Embedding Audio Cross-Attention Head.
Supports both:
  - sequential=True  (ASR): uses independent Text-Transformer transcript embedding e_transcript [B, 2048]
  - sequential=False (MCQ): uses independent Text-Transformer letter embedding e_A..e_H [B, 2048]
"""
import math
from pathlib import Path
import torch
from torch import nn

HIDDEN_DIM = 2048
AUDIO_DIM = 2048
MAX_OPTIONS = 8
LETTER_EMBS_PATH = Path("/path/to/workspace/audio_calibration_final/qwen_letter_transformer_embs.pt")


class AttentionAudioHead(nn.Module):
    def __init__(self, selected_train=None, num_heads: int = 4, attention_dropout: float = 0.2):
        super().__init__()
        if num_heads <= 0 or 128 % num_heads != 0:
            raise ValueError("num_heads must be a positive divisor of 128")
        if selected_train is None:
            selected_train = torch.zeros(2, 1)

        self.num_heads = num_heads
        self.attention_dropout = max(attention_dropout, 0.2)

        self.register_buffer("selected_mean", selected_train.mean())
        self.register_buffer("selected_std", selected_train.std().clamp_min(1e-6))

        if LETTER_EMBS_PATH.exists():
            letter_embs = torch.load(LETTER_EMBS_PATH, map_location="cpu", weights_only=True).float()
        else:
            letter_embs = torch.zeros((MAX_OPTIONS + 1, HIDDEN_DIM), dtype=torch.float32)
        self.register_buffer("qwen_letter_embs", letter_embs)

        # 1. Prompt Hidden ONLY (post-<|audio_eos|>) with Feature Dropout(0.3)
        self.prompt_proj = nn.Sequential(
            nn.LayerNorm(HIDDEN_DIM),
            nn.Dropout(0.3),
            nn.Linear(HIDDEN_DIM, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # 2. Candidate mean selected_logp (32) + Independent Text-Transformer Embedding projection (32)
        self.selected = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
        self.letter_proj = nn.Sequential(
            nn.LayerNorm(HIDDEN_DIM),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN_DIM, 32),
            nn.ReLU(),
        )

        branch_dim = 128 + 32 + 32  # 192
        self.query = nn.Linear(branch_dim, 128)
        self.audio_norm = nn.Sequential(nn.LayerNorm(AUDIO_DIM), nn.Dropout(0.3))
        self.audio_key = nn.Linear(AUDIO_DIM, 128)
        self.audio_value = nn.Linear(AUDIO_DIM, 128)
        self.audio_conv = nn.Conv1d(128, 128, kernel_size=5, padding=2, groups=128)

        self.pooling_dim = branch_dim + 128  # 320
        self.sentence_attention = nn.Sequential(
            nn.LayerNorm(self.pooling_dim),
            nn.Linear(self.pooling_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(self.pooling_dim),
            nn.Linear(self.pooling_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )
        self.audio_gate = nn.Sequential(nn.Linear(branch_dim + 128, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.audio_gate[-1].weight)
        nn.init.zeros_(self.audio_gate[-1].bias)
        self.last_audio_gate = None

    @staticmethod
    def _sinusoidal_position(length: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        positions = torch.arange(length, device=device, dtype=dtype)[:, None]
        freqs = torch.exp(torch.arange(0, width, 2, device=device, dtype=dtype) * (-math.log(10000.0) / width))
        angles = positions * freqs[None, :]
        pe = torch.zeros((length, width), device=device, dtype=dtype)
        pe[:, 0::2] = angles.sin()
        pe[:, 1::2] = angles.cos()
        return pe

    def forward(
        self,
        mean_logp_raw: torch.Tensor,
        audio: torch.Tensor,
        audio_mask: torch.Tensor,
        prompt_h: torch.Tensor,
        prompt_mask: torch.Tensor,
        option_idx: torch.Tensor | None = None,
        transcript_emb: torch.Tensor | None = None,
        sequential: bool = True,
    ):
        B, P, _ = prompt_h.shape
        head_dim = 128 // self.num_heads

        p_feat = self.prompt_proj(prompt_h)

        norm_logp = (mean_logp_raw.reshape(B, 1) - self.selected_mean) / self.selected_std
        logp_feat = self.selected(norm_logp)[:, None, :].expand(-1, P, -1)

        if sequential:
            if transcript_emb is None:
                raise ValueError("transcript_emb [B, 2048] is required when sequential=True")
            opt_emb = self.letter_proj(transcript_emb)[:, None, :].expand(-1, P, -1)
        else:
            if option_idx is None:
                raise ValueError("option_idx [B] is required when sequential=False")
            e_letter = self.qwen_letter_embs[option_idx]
            opt_emb = self.letter_proj(e_letter)[:, None, :].expand(-1, P, -1)

        query_features = torch.cat([p_feat, logp_feat, opt_emb], dim=-1)  # [B, P, 192]

        q = self.query(query_features)
        norm_audio = self.audio_norm(audio)
        k = self.audio_key(norm_audio)
        k = k + self._sinusoidal_position(k.shape[1], 128, k.device, k.dtype)[None, :, :]
        v = self.audio_value(norm_audio).masked_fill(~audio_mask[..., None], 0.0)
        v = v + self.audio_conv(v.transpose(1, 2)).transpose(1, 2)

        q = q.reshape(B, P, self.num_heads, head_dim)
        k = k.reshape(B, k.shape[1], self.num_heads, head_dim)
        v = v.reshape(B, v.shape[1], self.num_heads, head_dim)

        scores = torch.einsum("bphd,bthd->bhpt", q, k) / math.sqrt(head_dim)
        scores = scores.masked_fill(~audio_mask[:, None, None, :], torch.finfo(scores.dtype).min)
        weights = nn.functional.dropout(scores.softmax(dim=-1), p=self.attention_dropout, training=self.training)
        context = torch.einsum("bhpt,bthd->bphd", weights, v).flatten(-2)

        gate = self.audio_gate(torch.cat([query_features, context], dim=-1)).sigmoid()
        self.last_audio_gate = gate.detach().squeeze(-1)
        fused = torch.cat([query_features, gate * context], dim=-1)

        sent_scores = self.sentence_attention(fused).squeeze(-1)
        sent_scores = sent_scores.masked_fill(~prompt_mask, torch.finfo(sent_scores.dtype).min)
        sent_weights = sent_scores.softmax(dim=-1)
        pooled = torch.einsum("bp,bpd->bd", sent_weights, fused)
        return self.output(pooled).squeeze(-1)
