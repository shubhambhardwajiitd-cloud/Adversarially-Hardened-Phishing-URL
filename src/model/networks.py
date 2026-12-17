"""
Defender network: a character-level CNN over the URL text fused with an MLP
over the 30 lexical features.

The feature standardiser lives *inside* the model as buffers, so the scaler
used at inference is always the one the model was trained with (v1 shipped a
scaler that had been refit after training on the full dataset).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.model.encoding import MAX_LEN, PAD, VOCAB_SIZE


class Standardizer(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(num_features))
        self.register_buffer("std", torch.ones(num_features))

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean.copy_(torch.as_tensor(X.mean(0), dtype=torch.float32))
        std = X.std(0)
        std[std < 1e-6] = 1.0
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32))
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std + self.mean


class CharCNN(nn.Module):
    def __init__(self, emb_dim: int = 48, channels: int = 128, kernels=(3, 5, 7)):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, emb_dim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, channels, k, padding=k // 2) for k in kernels)
        self.out_dim = channels * len(kernels)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids != PAD).unsqueeze(1)                    # (B, 1, L)
        x = self.emb(ids.long()).transpose(1, 2)            # (B, E, L)
        pooled = []
        for conv in self.convs:
            h = torch.relu(conv(x)).masked_fill(~mask, -1e4)
            pooled.append(h.max(dim=2).values)
        return torch.cat(pooled, dim=1)


class HybridDefender(nn.Module):
    """``forward(ids, raw_features) → logits``; ``num_outputs`` = 1 (binary) or 3."""

    def __init__(self, num_features: int, num_outputs: int, hidden=(256, 128, 64), dropout: float = 0.2):
        super().__init__()
        self.num_features = num_features
        self.num_outputs = num_outputs
        self.scaler = Standardizer(num_features)
        self.char = CharCNN()
        self.feat = nn.Sequential(
            nn.Linear(num_features, 128), nn.ReLU(), nn.LayerNorm(128),
            nn.Linear(128, 128), nn.ReLU(),
        )
        layers, d = [], self.char.out_dim + 128
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.LayerNorm(h), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, num_outputs))
        self.head = nn.Sequential(*layers)

    def forward(self, ids: torch.Tensor, raw: torch.Tensor, scaled: bool = False) -> torch.Tensor:
        z = raw if scaled else self.scaler(raw)
        return self.forward_from(self.char(ids), z)

    def forward_from(self, char_repr: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Head on a precomputed char representation + *standardised* features.

        Lets feature-space PGD reuse one char-CNN pass across all its steps.
        """
        out = self.head(torch.cat([char_repr, self.feat(z)], dim=1))
        return out.squeeze(1) if self.num_outputs == 1 else out

    # convenience ------------------------------------------------------------
    @torch.no_grad()
    def predict_proba(self, ids: torch.Tensor, raw: torch.Tensor, batch: int = 4096) -> np.ndarray:
        self.eval()
        dev = next(self.parameters()).device
        outs = []
        for i in range(0, len(ids), batch):
            logits = self(ids[i:i + batch].to(dev), raw[i:i + batch].to(dev))
            p = torch.sigmoid(logits) if self.num_outputs == 1 else torch.softmax(logits, dim=1)
            outs.append(p.float().cpu())
        return torch.cat(outs).numpy() if outs else np.zeros((0,) if self.num_outputs == 1 else (0, self.num_outputs))


__all__ = ["HybridDefender", "Standardizer", "CharCNN", "MAX_LEN"]
