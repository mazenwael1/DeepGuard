import os
import cv2
import math
import argparse
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torchvision import transforms, models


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


def load_model(weights_path: str, device: str) -> nn.Module:
    model = LightweightModel()
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def detect_and_crop_face_bgr(frame_bgr, expand_ratio: float = 0.15):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(60, 60))
    if len(faces) == 0:
        return frame_bgr
    x, y, w, h = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
    pad = int(expand_ratio * max(w, h))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(frame_bgr.shape[1], x + w + pad)
    y2 = min(frame_bgr.shape[0], y + h + pad)
    return frame_bgr[y1:y2, x1:x2]


def sample_frames(video_path: str, num_frames: int) -> list:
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


def pool_probs(frame_probs: list, pool: str, q: float) -> float:
    if len(frame_probs) == 0:
        return 0.5
    a = np.array(frame_probs, dtype=np.float32)
    if pool == 'mean':
        return float(a.mean())
    if pool == 'median':
        return float(np.median(a))
    if pool == 'max':
        return float(a.max())
    if pool == 'quantile':
        return float(np.quantile(a, q))
    return float(a.mean())


def predict_image_prob(model: nn.Module, device: str, img_pil: Image.Image, tf: transforms.Compose, tta: bool) -> float:
    images = [img_pil]
    if tta:
        images.append(ImageOps.mirror(img_pil))
    probs = []
    with torch.no_grad():
        for im in images:
            tensor = tf(im).unsqueeze(0).to(device)
            logit = model(tensor)
            prob = torch.sigmoid(logit).item()
            probs.append(prob)
    return float(np.mean(probs))


def predict_video_probability(
    model: nn.Module,
    device: str,
    video_path: str,
    tf: transforms.Compose,
    num_frames: int,
    use_face_crop: bool,
    expand_ratio: float,
    pool: str,
    q: float,
    dual_crop: bool,
    tta: bool,
) -> float:
    frames_bgr = sample_frames(video_path, num_frames)
    if len(frames_bgr) == 0:
        return 0.5
    probs = []
    for bgr in frames_bgr:
        # full-frame branch
        rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_full = Image.fromarray(rgb_full)
        p_full = predict_image_prob(model, device, pil_full, tf, tta)

        if use_face_crop:
            bgr_crop = detect_and_crop_face_bgr(bgr, expand_ratio=expand_ratio)
            rgb_face = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
            pil_face = Image.fromarray(rgb_face)
            p_face = predict_image_prob(model, device, pil_face, tf, tta)
            p = (p_full + p_face) / 2.0 if dual_crop else p_face
        else:
            p = p_full

        probs.append(p)
    return pool_probs(probs, pool=pool, q=q)


def tune_threshold_on_subset(probs: np.ndarray, labels: np.ndarray) -> float:
    best_t, best_acc = 0.5, 0.0
    for t in np.linspace(0.2, 0.8, 25):
        pred = (probs >= t).astype(np.int32)
        acc = (pred == labels).mean()
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='models/best_lightweight.pth')
    parser.add_argument('--frames', type=int, default=9)
    parser.add_argument('--no-crop', action='store_true')
    parser.add_argument('--expand', type=float, default=0.15)
    parser.add_argument('--pool', type=str, default='mean', choices=['mean', 'median', 'max', 'quantile'])
    parser.add_argument('--q', type=float, default=0.7)
    parser.add_argument('--tta', action='store_true')
    parser.add_argument('--dual-crop', action='store_true')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("=" * 80)
    print("MULTI-FRAME VOTE TEST - WITH OPTIONAL FACE CROPPING")
    print("Device:", device)
    print("=" * 80)

    vid_path = os.path.join(os.path.expanduser("~"), ".cache", "kagglehub", "datasets", "ucimachinelearning", "deep-fake-detection-cropped-dataset", "versions", "1")
    csv_path = os.path.join(vid_path, 'dataset.csv')

    if not os.path.exists(args.weights):
        print("ERROR: Trained weights not found:", args.weights)
        return
    if not os.path.exists(csv_path):
        print("ERROR: dataset.csv not found at", csv_path)
        return

    df = pd.read_csv(csv_path).sample(frac=1, random_state=42).reset_index(drop=True)
    n = len(df)
    tune_end = max(1, int(n * 0.10))
    eval_end = tune_end + max(1, int(n * 0.10))
    tune_df = df[:tune_end]
    eval_df = df[tune_end:eval_end]

    print(f"Tune set: {len(tune_df)} | Eval set: {len(eval_df)}")

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    model = load_model(args.weights, device)

    num_frames = args.frames
    use_face_crop = not args.no_crop

    tune_probs = []
    tune_labels = []
    for _, row in tqdm(tune_df.iterrows(), total=len(tune_df), desc="Tuning"):
        p = predict_video_probability(
            model, device, row['path'], tf, num_frames, use_face_crop, args.expand, args.pool, args.q, args.dual_crop, args.tta
        )
        tune_probs.append(p)
        tune_labels.append(int(row['label']))
    tune_probs = np.array(tune_probs)
    tune_labels = np.array(tune_labels)
    thr = tune_threshold_on_subset(tune_probs, tune_labels)
    print(f"Chosen threshold: {thr:.3f}")

    eval_probs = []
    eval_labels = []
    for _, row in tqdm(eval_df.iterrows(), total=len(eval_df), desc="Evaluating"):
        p = predict_video_probability(
            model, device, row['path'], tf, num_frames, use_face_crop, args.expand, args.pool, args.q, args.dual_crop, args.tta
        )
        eval_probs.append(p)
        eval_labels.append(int(row['label']))
    eval_probs = np.array(eval_probs)
    eval_labels = np.array(eval_labels)
    eval_preds = (eval_probs >= thr).astype(np.int32)

    acc = accuracy_score(eval_labels, eval_preds)
    precision = precision_score(eval_labels, eval_preds, zero_division=0)
    recall = recall_score(eval_labels, eval_preds, zero_division=0)
    f1 = f1_score(eval_labels, eval_preds, zero_division=0)
    cm = confusion_matrix(eval_labels, eval_preds)

    print("\n" + "=" * 80)
    print("VOTE TEST RESULTS (multi-frame + face-crop)")
    print("=" * 80)
    print(f"Accuracy:  {acc*100:.2f}%")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-Score:  {f1:.3f}")
    print("\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"              Real    Fake")
    print(f"Actual Real   {cm[0][0]:4d}   {cm[0][1]:4d}")
    print(f"       Fake   {cm[1][0]:4d}   {cm[1][1]:4d}")
    print(f"\nReal Detection Rate: {cm[0][0]}/{cm[0].sum()} ({cm[0][0]/cm[0].sum()*100:.1f}%)")
    print(f"Fake Detection Rate: {cm[1][1]}/{cm[1].sum()} ({cm[1][1]/cm[1].sum()*100:.1f}%)")
    print("=" * 80)


if __name__ == "__main__":
    main()
