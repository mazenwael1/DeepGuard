import os
import argparse
import math
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models.video import r3d_18
from tqdm import tqdm

from src.model import XceptionLSTM
from src.data.transforms import get_image_transform, FaceAligner, HaarFaceAligner


def uniform_indices(num_frames: int, T: int) -> np.ndarray:
    if num_frames <= 0:
        return np.zeros(T, dtype=int)
    return np.linspace(0, max(num_frames - 1, 0), T).astype(int)


class VideoSequenceDataset(Dataset):
    def __init__(self, csv_path: str, T: int, image_size: int, mean, std, face_align: str = "none", frame_mode: bool = False, cap: int = 0):
        self.T = T
        self.frame_mode = frame_mode
        self.samples = []
        df = pd.read_csv(csv_path)
        if cap and len(df) > cap:
            # balance real/fake if labels provided
            if 'label' in df.columns:
                half = cap // 2
                real = df[df['label'] == 0].sample(n=min(half, (df['label'] == 0).sum()), random_state=42)
                fake = df[df['label'] == 1].sample(n=min(half, (df['label'] == 1).sum()), random_state=42)
                df = pd.concat([real, fake]).sample(frac=1, random_state=42)
            else:
                df = df.sample(n=cap, random_state=42)
        for _, row in df.iterrows():
            p = row['path'] if 'path' in df.columns else row[0]
            y = int(row['label'] if 'label' in df.columns else row[1])
            if os.path.isfile(p):
                self.samples.append((p, y))

        self.tf = get_image_transform(image_size, mean, std)
        self.face_aligner = None
        if face_align == 'mtcnn':
            try:
                self.face_aligner = FaceAligner(image_size=image_size)
            except Exception:
                self.face_aligner = None
        elif face_align == 'haar':
            self.face_aligner = HaarFaceAligner(image_size=image_size)

    def __len__(self):
        return len(self.samples)

    def _process_frame(self, frame: np.ndarray, image_size: int) -> torch.Tensor:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        if self.face_aligner is not None:
            pil = self.face_aligner(pil)
        return self.tf(pil)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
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
            x = self._process_frame(frame, 299)
            frames.append(x)
        cap.release()
        clip = torch.stack(frames, dim=0)  # (T,3,299,299)
        if self.frame_mode:
            # return frames flattened as (T,3,299,299) and label per-frame
            return clip, torch.tensor(float(y)), p
        return clip, torch.tensor(float(y)), p


def build_temporal_model(temporal: str, backbone_name: str, hidden: int, num_layers: int, bidir: bool, device: str):
    temporal = temporal.lower()
    if temporal in ("none", "lstm", "3dcnn"):
        pass
    else:
        temporal = "lstm"
    if temporal == "3dcnn":
        model = r3d_18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model.to(device), temporal
    model = XceptionLSTM(backbone_name=backbone_name, hidden=hidden, num_layers=num_layers, bidir=bidir, temporal=(temporal != "none"))
    return model.to(device), temporal


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(np.int64)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {"acc": acc, "precision": prec, "recall": rec, "f1": f1}


def train_one_epoch(model, loader, optimizer, device, temporal: str, use_amp: bool = False, scaler: Optional[torch.cuda.amp.GradScaler] = None):
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total = 0
    pbar = tqdm(loader, desc="Training", ncols=100)
    running = 0.0
    for clips, y, _ in pbar:
        if temporal == '3dcnn':
            # expects (B,C,T,H,W)
            x = clips.permute(0, 2, 1, 3, 4).to(device)
        else:
            # (B,T,C,H,W)
            x = clips.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        if use_amp and device.startswith('cuda') and scaler is not None:
            # Use new torch.amp autocast interface when available
            try:
                from contextlib import nullcontext
                autocast_ctx = torch.amp.autocast('cuda')
            except Exception:
                autocast_ctx = torch.cuda.amp.autocast()
            with autocast_ctx:
                logits = model(x) if temporal != '3dcnn' else model(x).squeeze(1)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            if temporal == '3dcnn':
                logits = model(x).squeeze(1)
            else:
                logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * clips.size(0)
        total += clips.size(0)
        running = 0.9 * running + 0.1 * float(loss.item()) if total > 0 else float(loss.item())
        pbar.set_postfix(loss=f"{float(loss.item()):.4f}", avg=f"{(total_loss/max(total,1)):.4f}")
    return total_loss / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, device, temporal: str):
    model.eval()
    probs = []
    labels = []
    pbar = tqdm(loader, desc="Evaluating", ncols=100)
    for clips, y, _ in pbar:
        if temporal == '3dcnn':
            x = clips.permute(0, 2, 1, 3, 4).to(device)
            logits = model(x).squeeze(1)
        else:
            x = clips.to(device)
            logits = model(x)
        p = torch.sigmoid(logits).cpu().numpy()
        probs.append(p)
        labels.append(y.numpy())
    y_prob = np.concatenate(probs, axis=0)
    y_true = np.concatenate(labels, axis=0).astype(np.int64)
    return compute_metrics(y_true, y_prob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, required=True, help='CSV with path,label')
    parser.add_argument('--val-csv', type=str, default=None)
    parser.add_argument('--image-size', type=int, default=299)
    parser.add_argument('--T', type=int, default=16)
    parser.add_argument('--face-align', type=str, default='haar', choices=['none', 'haar', 'mtcnn'])
    parser.add_argument('--temporal', type=str, default='lstm', choices=['lstm', '3dcnn', 'none'])
    parser.add_argument('--backbone', type=str, default='xception')
    parser.add_argument('--hidden', type=int, default=512)
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--bidir', action='store_true')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--train-cap', type=int, default=0)
    parser.add_argument('--val-cap', type=int, default=0)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', type=str, default=None, help='cuda or cpu (auto if None)')
    parser.add_argument('--amp', action='store_true', help='Enable mixed precision on CUDA')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Train split ratio when no val_csv is provided (e.g., 0.7 for 70/30)')
    parser.add_argument('--weights', type=str, default=None, help='Path to model weights (.pth) to load')
    parser.add_argument('--eval-only', action='store_true', help='Run evaluation only on --val-csv (no training)')
    args = parser.parse_args()

    device = (args.device or ('cuda' if torch.cuda.is_available() else 'cpu')).lower()
    if device.startswith('cuda') and torch.cuda.is_available():
        # Safer defaults on Windows to avoid sporadic CUDA illegal memory access
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # Datasets / loaders
    if args.eval_only:
        if not args.val_csv or not os.path.exists(args.val_csv):
            raise SystemExit("For --eval-only you must provide --val-csv pointing to a CSV file.")
        val_ds = VideoSequenceDataset(args.val_csv, T=args.T, image_size=args.image_size, mean=mean, std=std,
                                      face_align=args.face_align, frame_mode=False, cap=args.val_cap)
        train_ds = None
    else:
        train_ds = VideoSequenceDataset(args.csv, T=args.T, image_size=args.image_size, mean=mean, std=std,
                                        face_align=args.face_align, frame_mode=False, cap=args.train_cap)
        if args.val_csv and os.path.exists(args.val_csv):
            val_ds = VideoSequenceDataset(args.val_csv, T=args.T, image_size=args.image_size, mean=mean, std=std,
                                          face_align=args.face_align, frame_mode=False, cap=args.val_cap)
        else:
            # split train/val by provided ratio (default 70/30)
            n = len(train_ds)
            ratio = max(0.5, min(0.95, float(args.train_ratio)))  # clamp for safety
            idx = int(n * ratio)
            from torch.utils.data import Subset
            val_ds = Subset(train_ds, range(idx, n))
            train_ds = Subset(train_ds, range(0, idx))

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False)
    train_loader = None
    if train_ds is not None:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=False)

    model, temporal_used = build_temporal_model(args.temporal, args.backbone, args.hidden, args.layers, args.bidir, device)
    # Load weights if provided (supports eval-only or fine-tuning)
    if args.weights and os.path.exists(args.weights):
        state = torch.load(args.weights, map_location=device)
        model.load_state_dict(state, strict=False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scaler = None
    if args.amp and device.startswith('cuda'):
        # Use new torch.amp API
        try:
            scaler = torch.amp.GradScaler('cuda')
        except Exception:
            # Fallback for older versions
            scaler = torch.cuda.amp.GradScaler(enabled=True)

    if args.eval_only:
        metrics = evaluate(model, val_loader, device, temporal_used)
        print("================ EVAL-ONLY (video-level) ================")
        print(f"Accuracy:  {metrics['acc']*100:.2f}%")
        print(f"Precision: {metrics['precision']:.3f}")
        print(f"Recall:    {metrics['recall']:.3f}")
        print(f"F1:        {metrics['f1']:.3f}")
        return
    else:
        best = {"acc": 0.0}
        for epoch in range(1, args.epochs + 1):
            tr_loss = train_one_epoch(model, train_loader, optimizer, device, temporal_used, use_amp=(args.amp and device.startswith('cuda')), scaler=scaler)
            metrics = evaluate(model, val_loader, device, temporal_used)
            print(f"Epoch {epoch}: train_loss={tr_loss:.4f} | Val Acc={metrics['acc']*100:.2f}% Prec={metrics['precision']:.3f} Rec={metrics['recall']:.3f} F1={metrics['f1']:.3f}")
            if metrics['acc'] > best['acc']:
                best = metrics.copy()
                os.makedirs('models', exist_ok=True)
                torch.save(model.state_dict(), os.path.join('models', 'best_xception_temporal.pth'))

        print("================ BEST (video-level) ================")
        print(f"Accuracy:  {best['acc']*100:.2f}%")
        print(f"Precision: {best['precision']:.3f}")
        print(f"Recall:    {best['recall']:.3f}")
        print(f"F1:        {best['f1']:.3f}")


if __name__ == '__main__':
    main()


