import timm
import torch.nn as nn


def create_xception_backbone(model_name: str = "xception", pretrained: bool = True, global_pool: str = "avg"):
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool=global_pool)
    feat_dim = model.num_features if hasattr(model, "num_features") else 2048
    return model, feat_dim


class FrameEncoder(nn.Module):
    def __init__(self, model_name: str = "xception", pretrained: bool = True):
        super().__init__()
        self.backbone, self.feat_dim = create_xception_backbone(model_name, pretrained)

    def forward(self, x_bchw):
        return self.backbone(x_bchw)





