"""No-Acoustic Ablation (H + L + E only): Prompt Hidden + Candidate LogP + Independent Qwen Letter Embedding.
Identical to head_abcd_letter_ctx.py except the Audio Cross-Attention & Acoustic Gate branches are removed.
"""
from pathlib import Path
import torch
from torch import nn

HIDDEN_DIM = 2048
AUDIO_DIM = 2048
TOKEN_FEATURE_DIM = 4101
MAX_OPTIONS = 8
LETTER_EMBS_PATH = Path("/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/qwen_letter_transformer_embs.pt")

USE_AUDIO = False
USE_PROB = True
USE_TEXT = True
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

        if LETTER_EMBS_PATH.exists():
            letter_embs = torch.load(LETTER_EMBS_PATH, map_location="cpu", weights_only=True).float()
        else:
            letter_embs = torch.zeros((MAX_OPTIONS + 1, HIDDEN_DIM), dtype=torch.float32)
        self.register_buffer("qwen_letter_embs", letter_embs)

        # 1. H: Prompt Hidden ONLY with Feature Dropout(0.3)
        self.prompt_proj = nn.Sequential(
            nn.LayerNorm(HIDDEN_DIM),
            nn.Dropout(0.3),
            nn.Linear(HIDDEN_DIM, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # 2. L + E: Candidate mean selected_logp (32) + Independent Letter Transformer Embedding (32)
        self.selected = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
        self.letter_proj = nn.Sequential(
            nn.LayerNorm(HIDDEN_DIM),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN_DIM, 32),
            nn.ReLU(),
        )
        branch_dim = 128 + 32 + 32  # 192 (H + L + E)

        # No Audio Cross-Attention / No Acoustic Gate
        self.pooling_dim = 320  # compatibility attr for load_head check; actual H+L+E dim is branch_dim=192
        self.sentence_attention = nn.Sequential(
            nn.LayerNorm(branch_dim),
            nn.Linear(branch_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(branch_dim),
            nn.Linear(branch_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, token, token_mask, audio, audio_mask, prompt_h, prompt_mask, option_idx):
        B, P, _ = prompt_h.shape

        p_feat = self.prompt_proj(prompt_h)

        raw_logp = (token[..., HIDDEN_DIM : HIDDEN_DIM + 1] - self.selected_mean) / self.selected_std
        mask_f = token_mask.unsqueeze(-1).float()
        mean_logp = (raw_logp * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        logp_feat = self.selected(mean_logp)[:, None, :].expand(-1, P, -1)

        e_letter = self.qwen_letter_embs[option_idx]
        opt_emb = self.letter_proj(e_letter)[:, None, :].expand(-1, P, -1)

        fused = torch.cat([p_feat, logp_feat, opt_emb], dim=-1)  # [B, P, 192]

        sent_scores = self.sentence_attention(fused).squeeze(-1)
        sent_scores = sent_scores.masked_fill(~prompt_mask, torch.finfo(sent_scores.dtype).min)
        sent_weights = sent_scores.softmax(dim=-1)
        pooled = torch.einsum("bp,bpd->bd", sent_weights, fused)
        return self.output(pooled).squeeze(-1)
