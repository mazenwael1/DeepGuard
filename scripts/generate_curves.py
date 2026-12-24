import os
import argparse
import numpy as np
import sys

# Use non-interactive backend for saving figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Ensure repo root is on sys.path so we can import sibling modules (e.g., xception_temporal.py)
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from xception_temporal import VideoSequenceDataset, build_temporal_model


@torch.no_grad()
def predict_probs(model, loader, device: str, temporal: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs = []
    labels = []
    for clips, y, _ in loader:
        if temporal == "3dcnn":
            x = clips.permute(0, 2, 1, 3, 4).to(device)  # (B,C,T,H,W)
            logits = model(x).squeeze(1)
        else:
            x = clips.to(device)  # (B,T,C,H,W)
            logits = model(x)
        p = torch.sigmoid(logits).detach().cpu().numpy()
        probs.append(p)
        labels.append(y.numpy())
    y_prob = np.concatenate(probs, axis=0).astype(np.float32)
    y_true = np.concatenate(labels, axis=0).astype(np.int64)
    return y_true, y_prob


def save_roc(y_true: np.ndarray, y_prob: np.ndarray, out_png: str) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", lw=1, label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    return float(roc_auc)


def save_pr(y_true: np.ndarray, y_prob: np.ndarray, out_png: str) -> float:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, lw=2, label=f"AUC = {pr_auc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    return float(pr_auc)


def save_cm(y_true: np.ndarray, y_prob: np.ndarray, out_png: str, threshold: float = 0.5):
    y_pred = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "Fake"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Confusion Matrix (thr={threshold:.2f})")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="CSV with columns path,label (absolute paths recommended)")
    ap.add_argument("--weights", required=True, help="Path to .pth weights")
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--temporal", default="lstm", choices=["lstm", "none", "3dcnn"])
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--face-align", type=str, default="haar", choices=["none", "haar", "mtcnn"])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--cap", type=int, default=0, help="Optional cap/balanced subsample (0 = no cap)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tag", type=str, default="run", help="Suffix tag for filenames")
    args = ap.parse_args()

    device = (args.device or ("cuda" if torch.cuda.is_available() else "cpu")).lower()
    os.makedirs("outputs/plots", exist_ok=True)

    ds = VideoSequenceDataset(
        args.csv,
        T=args.T,
        image_size=args.image_size,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
        face_align=args.face_align,
        frame_mode=False,
        cap=args.cap,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False)

    model, temporal_used = build_temporal_model(args.temporal, args.backbone, hidden=512, num_layers=1, bidir=False, device=device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state, strict=False)

    y_true, y_prob = predict_probs(model, loader, device=device, temporal=temporal_used)

    # Save raw outputs for paper reproducibility
    npz_path = os.path.join("outputs", "plots", f"preds_{args.tag}.npz")
    np.savez_compressed(npz_path, y_true=y_true, y_prob=y_prob)

    roc_path = os.path.join("outputs", "plots", f"roc_{args.tag}.png")
    pr_path = os.path.join("outputs", "plots", f"pr_{args.tag}.png")
    cm_path = os.path.join("outputs", "plots", f"cm_{args.tag}.png")

    roc_auc = save_roc(y_true, y_prob, roc_path)
    pr_auc = save_pr(y_true, y_prob, pr_path)
    save_cm(y_true, y_prob, cm_path, threshold=float(args.threshold))

    print("Saved:")
    print(" ", npz_path)
    print(" ", roc_path, f"(AUC={roc_auc:.3f})")
    print(" ", pr_path, f"(AUC={pr_auc:.3f})")
    print(" ", cm_path)


if __name__ == "__main__":
    main()


