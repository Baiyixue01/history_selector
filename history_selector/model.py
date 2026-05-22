from __future__ import annotations

import torch
from torch import nn


class PairwiseHistorySelector(nn.Module):
    def __init__(
        self,
        action_dim: int,
        text_dim: int,
        hidden_dim: int = 256,
        op_dim: int = 32,
        dropout: float = 0.1,
        rel_dim: int = 5,
        num_ops: int = 3,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.text_dim = text_dim
        self.hidden_dim = hidden_dim
        self.op_dim = op_dim
        self.rel_dim = rel_dim
        self.op_embedding = nn.Embedding(num_ops, op_dim)
        self.current_encoder = nn.Sequential(
            nn.Linear(action_dim + text_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.history_encoder = nn.Sequential(
            nn.Linear(action_dim + text_dim + op_dim + 1 + rel_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 4 + rel_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        op = self.op_embedding(batch["history_op"])
        current = torch.cat(
            [batch["current_action"], batch["current_text"], batch["current_step"]],
            dim=-1,
        )
        history = torch.cat(
            [batch["history_action"], batch["history_text"], op, batch["history_step"], batch["rel"]],
            dim=-1,
        )
        q = self.current_encoder(current)
        h = self.history_encoder(history)
        pair = torch.cat([q, h, q * h, torch.abs(q - h), batch["rel"]], dim=-1)
        return self.scorer(pair).squeeze(-1)

    def checkpoint_config(self) -> dict:
        return {
            "action_dim": self.action_dim,
            "text_dim": self.text_dim,
            "hidden_dim": self.hidden_dim,
            "op_dim": self.op_dim,
            "rel_dim": self.rel_dim,
        }

