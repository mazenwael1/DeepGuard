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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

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
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(arr.shape[1], x + w + mx)
        y2 = min(arr.shape[0], y + h + my)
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
            x = self.tf(pil)
            frames.append(x)
        cap.release()
        clip = torch.stack(frames, dim=0)
        return clip, torch.tensor(float(y), dtype=torch.float32), p


@torch.no_grad()
def evaluate_clean(model: nn.Module, loader: DataLoader, device: str):
    model.eval()
    probs = []
    labels = []
    for clips, y, _ in loader:
        clips = clips.to(device)
        y = y.to(device)
        logits = model(clips)
        p = torch.sigmoid(logits).cpu().numpy()
        probs.append(p)
        labels.append(y.cpu().numpy())
    return np.concatenate(probs, axis=0), np.concatenate(labels, axis=0)


def evaluate_adv(model: nn.Module, loader: DataLoader, device: str, attack: str, eps: float, clip_min: float, clip_max: float):
    prev_mode = model.training
    model.train()
    probs = []
    labels = []
    criterion = nn.BCEWithLogitsLoss()
    for clips, y, _ in loader:
        clips = clips.to(device)
        clips = clips.detach().requires_grad_(True)
        y = y.to(device)
        logits = model(clips)
        loss = criterion(logits, y)
        model.zero_grad()
        grad = torch.autograd.grad(loss, clips, retain_graph=False, allow_unused=True)[0]
        if grad is None:
            grad = torch.zeros_like(clips)
        if len(probs) == 0:
            print(f"[DEBUG] grad abs max: {grad.abs().max().item():.6f}")
        if attack == 'fgsm':
            adv = clips + eps * grad.sign()
        elif attack == 'pgd':
            adv = clips.clone()
            adv = adv + eps * torch.randn_like(adv).sign()
            adv = torch.clamp(adv, clip_min, clip_max)
            for _ in range(3):
                adv.requires_grad = True
                logits_adv = model(adv)
                loss_adv = criterion(logits_adv, y)
                model.zero_grad()
                grad_adv = torch.autograd.grad(loss_adv, adv, retain_graph=False, allow_unused=True)[0]
                if grad_adv is None:
                    grad_adv = torch.zeros_like(adv)
                adv = adv + (eps / 2.0) * grad_adv.sign()
                adv = torch.min(torch.max(adv, clips - eps), clips + eps)
                adv = torch.clamp(adv, clip_min, clip_max).detach()
        else:
            raise ValueError(f"Unsupported attack: {attack}")
        clips.requires_grad_(False)
        adv = torch.clamp(adv, clip_min, clip_max)
        if len(probs) == 0:
            print(f"[DEBUG] delta abs max: {(adv - clips).abs().max().item():.6f}")
        with torch.no_grad():
            logits_adv = model(adv)
            p = torch.sigmoid(logits_adv).cpu().numpy()
        probs.append(p)
        labels.append(y.cpu().numpy())
    model.train(prev_mode)
    return np.concatenate(probs, axis=0), np.concatenate(labels, axis=0)


def compute_metrics(probs: np.ndarray, labels: np.ndarray):
    preds = (probs >= 0.5).astype(np.int64)
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    cm = confusion_matrix(labels, preds)
    return acc, prec, rec, f1, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', type=str, required=True)
    ap.add_argument('--weights', type=str, default='models/best_xception_temporal.pth')
    ap.add_argument('--backbone', type=str, default='convnext_tiny')
    ap.add_argument('--image-size', type=int, default=224)
    ap.add_argument('--T', type=int, default=16)
    ap.add_argument('--face-align', type=str, default='haar', choices=['none', 'haar'])
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--device', type=str, default=None)
    ap.add_argument('--attack', type=str, default='fgsm', choices=['fgsm', 'pgd'])
    ap.add_argument('--epsilon', type=float, default=0.01)
    ap.add_argument('--clip-min', type=float, default=-3.0)
    ap.add_argument('--clip-max', type=float, default=3.0)
    args = ap.parse_args()

    device = (args.device or ('cuda' if torch.cuda.is_available() else 'cpu')).lower()

    dataset = SimpleVideoDataset(args.csv, T=args.T, image_size=args.image_size, face_align=args.face_align)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False)

    model = XceptionLSTM(backbone_name=args.backbone, temporal=True).to(device)
    if os.path.exists(args.weights):
        state = torch.load(args.weights, map_location=device)
        model.load_state_dict(state, strict=False)

    clean_probs, clean_labels = evaluate_clean(model, loader, device)
    clean_acc, clean_prec, clean_rec, clean_f1, clean_cm = compute_metrics(clean_probs, clean_labels)
    print("================ CLEAN ==================")
    print(f"Accuracy:  {clean_acc*100:.2f}%")
    print(f"Precision: {clean_prec:.3f}")
    print(f"Recall:    {clean_rec:.3f}")
    print(f"F1:        {clean_f1:.3f}")
    print(clean_cm)

    adv_probs, adv_labels = evaluate_adv(model, loader, device, args.attack.lower(), args.epsilon, args.clip_min, args.clip_max)
    adv_acc, adv_prec, adv_rec, adv_f1, adv_cm = compute_metrics(adv_probs, adv_labels)
    print(f"================ {args.attack.upper()} (eps={args.epsilon}) ==================")
    print(f"Accuracy:  {adv_acc*100:.2f}%")
    print(f"Precision: {adv_prec:.3f}")
    print(f"Recall:    {adv_rec:.3f}")
    print(f"F1:        {adv_f1:.3f}")
    print(adv_cm)


if __name__ == "__main__":
    main()

