import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import cv2
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

from src.model import XceptionLSTM


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def uniform_indices(num_frames: int, T: int) -> np.ndarray:
    if num_frames <= 0:
        return np.zeros(T, dtype=int)
    return np.linspace(0, max(num_frames - 1, 0), T).astype(int)


class SimpleVideoDataset(Dataset):
    def __init__(self, csv_path: str, T: int, image_size: int, face_align: str = "none"):
        self.T = T
        self.samples = []
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            p = row['path']
            y = int(row['label'])
            if os.path.isfile(p):
                self.samples.append((p, y))
        self.tf = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.face_align = face_align.lower()
        if self.face_align == 'haar':
            self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        else:
            self.cascade = None

    def __len__(self):
        return len(self.samples)

    def _align(self, pil: Image.Image) -> Image.Image:
        if self.cascade is None:
            return pil
        arr = np.array(pil.convert('RGB'))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, flags=cv2.CASCADE_SCALE_IMAGE)
        if faces is None or len(faces) == 0:
            return pil
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        mx = int(0.2 * w)
        my = int(0.2 * h)
        x1 = max(0, x - mx); y1 = max(0, y - my)
        x2 = min(arr.shape[1], x + w + mx); y2 = min(arr.shape[0], y + h + my)
        crop = arr[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else arr
        return Image.fromarray(crop)

    def __getitem__(self, idx):
        p, y = self.samples[idx]
        cap = cv2.VideoCapture(p)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idxs = uniform_indices(total if total > 0 else self.T, self.T)
        frames = []
        for k in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = np.zeros((299, 299, 3), dtype=np.uint8)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            pil = self._align(pil)
            x = self.tf(pil)  # (3,H,W)
            frames.append(x)
        cap.release()
        clip = torch.stack(frames, dim=0)  # (T,3,H,W)
        return clip, torch.tensor(float(y), dtype=torch.float32), p


@torch.no_grad()
def predict_video_probs(model: nn.Module, loader: DataLoader, device: str, temporal: bool) -> (np.ndarray, np.ndarray):
    model.eval()
    probs = []
    labels = []
    for clips, y, _ in loader:
        # (B,T,C,H,W)
        x = clips.to(device)
        logits = model(x)
        p = torch.sigmoid(logits).cpu().numpy()
        probs.append(p)
        labels.append(y.numpy())
    return np.concatenate(probs, axis=0), np.concatenate(labels, axis=0).astype(np.int64)


@torch.no_grad()
def predict_pca_probs(pipeline_path: str, csv_path: str, embed_frames: int, device: str) -> np.ndarray:
    pipe = joblib.load(pipeline_path)
    try:
        eff = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    except Exception:
        eff = efficientnet_b0(weights=None)
    eff.to(device); eff.eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    df = pd.read_csv(csv_path)
    probs = []
    for _, row in df.iterrows():
        p = row['path']
        cap = cv2.VideoCapture(p)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idxs = uniform_indices(total if total > 0 else embed_frames, embed_frames)
        feats = []
        for k in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            x = tf(pil).unsqueeze(0).to(device)
            f = eff.features(x)
            f = nn.functional.adaptive_avg_pool2d(f, (1, 1)).flatten(1)  # (1,1280)
            feats.append(f.cpu().numpy()[0])
        cap.release()
        if len(feats) == 0:
            vec = np.zeros((1280,), dtype=np.float32)
        else:
            vec = np.mean(np.stack(feats, axis=0), axis=0).astype(np.float32)
        # pipeline expects 2D
        pr = pipe.predict_proba(vec.reshape(1, -1))[:, 1][0]
        probs.append(pr)
    return np.array(probs, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val-csv', type=str, required=True)
    ap.add_argument('--weights-video', type=str, default='models/best_xception_temporal.pth')
    ap.add_argument('--backbone', type=str, default='convnext_tiny')
    ap.add_argument('--image-size', type=int, default=224)
    ap.add_argument('--T', type=int, default=16)
    ap.add_argument('--face-align', type=str, default='haar', choices=['none', 'haar'])
    ap.add_argument('--pca-pipeline', type=str, default='models/pca_logreg_pipeline.joblib')
    ap.add_argument('--pca-frames', type=int, default=8)
    ap.add_argument('--alpha', type=float, default=0.7, help='ensemble weight for video model')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--device', type=str, default=None)
    args = ap.parse_args()

    device = (args.device or ('cuda' if torch.cuda.is_available() else 'cpu')).lower()

    # 1) Video model probabilities
    ds = SimpleVideoDataset(args.val_csv, T=args.T, image_size=args.image_size, face_align=args.face_align)
    ld = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False)
    model = XceptionLSTM(backbone_name=args.backbone, temporal=True).to(device)
    if os.path.exists(args.weights_video):
        state = torch.load(args.weights_video, map_location=device)
        model.load_state_dict(state, strict=False)
    pv, y = predict_video_probs(model, ld, device, temporal=True)

    # 2) PCA probabilities (EfficientNet-B0 embeddings on-the-fly)
    pp = predict_pca_probs(args.pca_pipeline, args.val_csv, embed_frames=args.pca_frames, device=device)

    # 3) Ensemble
    alpha = float(args.alpha)
    pe = alpha * pv + (1.0 - alpha) * pp
    y_pred = (pe >= 0.5).astype(np.int64)

    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, zero_division=0)
    rec = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    cm = confusion_matrix(y, y_pred)

    print("================ ENSEMBLE (video + PCA) ================")
    print(f"Alpha (video): {alpha:.2f}")
    print(f"Accuracy:  {acc*100:.2f}%")
    print(f"Precision: {prec:.3f}")
    print(f"Recall:    {rec:.3f}")
    print(f"F1:        {f1:.3f}")
    print(cm)


if __name__ == "__main__":
    main()


