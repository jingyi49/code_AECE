"""Linear Probe baseline: Frozen Hidden State -> Linear Layer -> Sigmoid.

Drop-in compatible with train_3dom_s1.py and eval_bench_e2e.py.
Uses ONLY the frozen last-layer hidden state of the generated answer token (2048-d)
followed by a single Linear(2048, 1) layer (2,049 params) -> sigmoid.
"""
import torch
from torch import nn

HIDDEN_DIM = 2048
AUDIO_DIM = 2048
TOKEN_FEATURE_DIM = 4101
MAX_OPTIONS = 8

USE_AUDIO = False
USE_PROB = False
USE_TEXT = False
USE_TOP4 = False


class AttentionAudioHead(nn.Module):
    def __init__(self, selected_train=None, num_heads: int = 4, attention_dropout: float = 0.2):
        super().__init__()
        if selected_train is None:
            selected_train = torch.zeros(2, 1)
        self.register_buffer("selected_mean", selected_train.mean())
        self.register_buffer("selected_std", selected_train.std().clamp_min(1e-6))
        self.register_buffer("top4_mean", torch.zeros(4))
        self.register_buffer("top4_std", torch.ones(4))
        self.pooling_dim = 320  # compatibility attribute for load_head check
        self.audio_gate = True  # compatibility attribute for load_head check
        self.linear = nn.Linear(HIDDEN_DIM, 1)

    def forward(self, token, token_mask, audio, audio_mask, prompt_h, prompt_mask, option_idx):
        h = token[:, 0, :HIDDEN_DIM]
        return self.linear(h).squeeze(-1)
