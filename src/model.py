import torch
from torch import nn
import timm

class XceptionLSTM(nn.Module):
    def __init__(self, backbone_name: str = 'xception', hidden: int = 512, num_layers: int = 1, bidir: bool = False, temporal: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool='avg')
        self.temporal = temporal
        # Determine feature dimension from backbone
        feat_dim = getattr(self.backbone, 'num_features', None)
        if feat_dim is None:
            # Fallback: run a tiny forward to infer
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 299, 299)
                feat_dim = self.backbone(dummy).shape[1]
        if self.temporal:
            self.lstm = nn.LSTM(input_size=feat_dim, hidden_size=hidden,
                                 num_layers=num_layers, batch_first=True, bidirectional=bidir)
            self.fc = nn.Linear(hidden * (2 if bidir else 1), 1)
        else:
            self.lstm = None
            self.fc_image = nn.Linear(feat_dim, 1)

    @torch.no_grad()
    def frame_features(self, frames_bchw: torch.Tensor) -> torch.Tensor:
        return self.backbone(frames_bchw)  # (B*T, feat_dim)

    def forward(self, x_btchw: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x_btchw.shape
        feats = self.frame_features(x_btchw.view(B*T, C, H, W)).view(B, T, -1)
        if self.temporal:
            hseq, (hT, _) = self.lstm(feats)
            logits = self.fc(hT[-1]).squeeze(1)
            return logits
        else:
            # Average across time if T>1, or use single frame features
            pooled = feats.mean(dim=1)
            logits = self.fc_image(pooled).squeeze(1)
            return logits
