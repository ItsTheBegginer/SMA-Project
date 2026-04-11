"""
Lightweight LSTM-based binary classifier for fake news detection.
CPU-friendly: small embedding dim, single LSTM layer.
"""

import torch
import torch.nn as nn


class FakeNewsLSTM(nn.Module):
    def __init__(
        self,
        vocab_size:   int,
        embed_dim:    int = 128,
        hidden_dim:   int = 128,
        num_layers:   int = 1,
        dropout:      float = 0.3,
        pad_idx:      int = 0,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=pad_idx
        )
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout  = nn.Dropout(dropout)
        self.fc       = nn.Linear(hidden_dim, 1)
        self.sigmoid  = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len)
        embedded = self.dropout(self.embedding(x))          # (B, L, E)
        _, (hidden, _) = self.lstm(embedded)                # hidden: (1, B, H)
        out = self.fc(self.dropout(hidden.squeeze(0)))      # (B, 1)
        return self.sigmoid(out).squeeze(1)                 # (B,)
