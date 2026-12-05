"""Reliability-aware Transformer classifier (Model C)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from rapo_its.config import cfg, FEAT_DIM, get_global_dim


class ReliabilityAttentionPooling(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.score = nn.Linear(hidden, 1)

    def forward(self, hidden, reliability, padding_mask):
        scores = self.score(hidden).squeeze(-1)
        scores = scores + torch.log(reliability.clamp_min(1e-4))
        scores = scores.masked_fill(
            padding_mask, torch.finfo(scores.dtype).min
        )
        weights = F.softmax(scores, dim=-1)
        return (weights.unsqueeze(-1) * hidden).sum(dim=1), weights


class ReliabilityModelC(nn.Module):
    def __init__(self, global_dim=None):
        super().__init__()
        hidden = cfg.classifier_hidden
        # v8-S8: global feature dim read at construction (not at import).
        self.global_dim = int(get_global_dim() if global_dim is None else global_dim)
        self.input_projection = nn.Sequential(
            nn.Linear(FEAT_DIM, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=cfg.classifier_heads,
            dim_feedforward=hidden * 3,
            dropout=cfg.classifier_dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=cfg.classifier_layers
        )
        self.pool = ReliabilityAttentionPooling(hidden)
        self.global_projection = nn.Sequential(
            nn.Linear(self.global_dim, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, hidden),
        )
        self.fusion = nn.LayerNorm(hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(cfg.classifier_dropout),
            nn.Linear(hidden // 2, 2),
        )

    def forward(self, batch):
        reliability = batch["reliability"]
        hidden = self.input_projection(batch["features"])
        gate = cfg.reliability_floor + (
            1.0 - cfg.reliability_floor
        ) * reliability
        hidden = hidden * gate.unsqueeze(-1)
        hidden = self.encoder(
            hidden, src_key_padding_mask=batch["padding_mask"]
        )
        pooled, attention = self.pool(
            hidden, reliability, batch["padding_mask"]
        )
        pooled = self.fusion(
            pooled + self.global_projection(batch["global_features"])
        )
        logits = self.classifier(pooled)
        return {
            "logits": logits,
            "probs": F.softmax(logits, dim=-1),
            "attention": attention,
        }
