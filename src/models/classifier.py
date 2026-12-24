import torch
from torch import nn
from .xception_backbone import FrameEncoder
from .lstm_head import LSTMHead


class XceptionLSTMClassifier(nn.Module):
    def __init__(self, temporal_type: str = "lstm", lstm_hidden: int = 256, lstm_layers: int = 2, bidirectional: bool = False):
        super().__init__()
        self.frame_encoder = FrameEncoder("xception", pretrained=True)
        self.temporal_type = temporal_type
        if temporal_type == "lstm":
            self.temporal = LSTMHead(self.frame_encoder.feat_dim, hidden=lstm_hidden, num_layers=lstm_layers, bidirectional=bidirectional)
            cls_in = self.temporal.output_dim
        else:
            raise NotImplementedError("Only LSTM temporal head implemented in scaffold")
        self.classifier = nn.Linear(cls_in, 1)

    def forward(self, clip_btchw):
        B, T, C, H, W = clip_btchw.shape
        feats = self.frame_encoder(clip_btchw.view(B*T, C, H, W))  # (B*T, D)
        seq = feats.view(B, T, -1)
        hT = self.temporal(seq)
        logit = self.classifier(hT).squeeze(1)
        return logit





