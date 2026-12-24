import torch
from torch import nn


class LSTMHead(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 256, num_layers: int = 2, bidirectional: bool = False):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden, num_layers=num_layers,
                            batch_first=True, bidirectional=bidirectional)
        self.output_dim = hidden * (2 if bidirectional else 1)

    def forward(self, seq_btd):
        # seq_btd: (B,T,D)
        _, (hT, _) = self.lstm(seq_btd)
        h_last = hT[-1]  # (B, H*(2?))
        return h_last





