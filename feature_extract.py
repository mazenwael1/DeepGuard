import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from tqdm import tqdm
from torchvision import transforms, models
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class LightweightModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.mobilenet_v2(pretrained=False)
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.backbone(x).squeeze(1)


class BackboneEmbedder(nn.Module):
    def __init__(self, trained: LightweightModel):
        super().__init__()
        self.features = trained.backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        with torch.no_grad():
            f = self.features(x)
            f = self.pool(f).flatten(1)
        return f  # shape (B, 1280)


class EfficientNetEmbedder(nn.Module):
    def __init__(self, eff_model: nn.Module):
        super().__init__()
        # torchvision efficientnet exposes .features
        self.features = eff_model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        with torch.no_grad():
            f = self.features(x)
            f = self.pool(f).flatten(1)
        return f  # shape (B, 1280)


def sample_frames(video_path: str, num_frames: int):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    idxs = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frames.append(frame)
    cap.release()
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='models/best_lightweight.pth', help='Only used for backbone=mobilenetv2')
    parser.add_argument('--backbone', type=str, default='mobilenetv2', choices=['mobilenetv2', 'efficientnet_b0'])
    parser.add_argument('--frames', type=int, default=5)
    parser.add_argument('--train-cap', type=int, default=2000)
    parser.add_argument('--val-cap', type=int, default=400)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    vid_path = os.path.join(os.path.expanduser("~"), ".cache", "kagglehub", "datasets", "ucimachinelearning", "deep-fake-detection-cropped-dataset", "versions", "1")
    csv_path = os.path.join(vid_path, 'dataset.csv')
    assert os.path.exists(csv_path), f"dataset.csv not found at {csv_path}"
    if args.backbone == 'mobilenetv2':
        assert os.path.exists(args.weights), f"weights not found at {args.weights}"

    df = pd.read_csv(csv_path).sample(frac=1, random_state=42).reset_index(drop=True)
    train_size = int(len(df) * 0.85)
    train_df = df[:train_size]
    val_df = df[train_size:]

    def balance_cap(fr: pd.DataFrame, cap: int):
        if cap <= 0 or len(fr) <= cap:
            return fr
        half = cap // 2
        real = fr[fr['label'] == 0].sample(n=min(half, (fr['label'] == 0).sum()), random_state=42)
        fake = fr[fr['label'] == 1].sample(n=min(half, (fr['label'] == 1).sum()), random_state=42)
        return pd.concat([real, fake]).sample(frac=1, random_state=42)

    train_df = balance_cap(train_df, args.train_cap)
    val_df = balance_cap(val_df, args.val_cap)

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Build embedder according to backbone
    if args.backbone == 'mobilenetv2':
        lm = LightweightModel()
        lm.load_state_dict(torch.load(args.weights, map_location=device))
        lm.to(device)
        lm.eval()
        embedder = BackboneEmbedder(lm).to(device)
        feat_dim = 1280
    else:
        # EfficientNet-B0 with ImageNet weights (fallback to none if download blocked)
        try:
            eff = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        except Exception:
            eff = efficientnet_b0(weights=None)
        eff.to(device)
        eff.eval()
        embedder = EfficientNetEmbedder(eff).to(device)
        feat_dim = 1280
    embedder.eval()

    def embed_video(path: str) -> np.ndarray:
        frames = sample_frames(path, args.frames)
        if len(frames) == 0:
            return np.zeros((feat_dim,), dtype=np.float32)
        vecs = []
        for bgr in frames:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            x = tf(img).unsqueeze(0).to(device)
            with torch.no_grad():
                v = embedder(x).cpu().numpy()[0]
                vecs.append(v)
        return np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)

    os.makedirs('features', exist_ok=True)

    def build_split(split_df: pd.DataFrame, name: str):
        X, y = [], []
        for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Embedding {name}"):
            X.append(embed_video(row['path']))
            y.append(int(row['label']))
        X = np.stack(X, axis=0)
        y = np.array(y, dtype=np.int64)
        out = os.path.join('features', f'{name}_{args.backbone}_{args.frames}f.npz')
        np.savez_compressed(out, X=X, y=y)
        print(f"Saved {name} features to {out} | X: {X.shape} y: {y.shape}")

    build_split(train_df, 'train')
    build_split(val_df, 'val')


if __name__ == '__main__':
    from PIL import Image  # ensure PIL is available here
    main()
