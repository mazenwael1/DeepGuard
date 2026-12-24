import os
import argparse
import torch
from torch.utils.data import DataLoader
from src.data_loader import CSVMediaDataset
from src.model import XceptionLSTM
from src.utils import evaluate as eval_video_metrics
import pandas as pd


def build_or_load_csv(img_root: str, csv_path: str) -> str:
    """
    Use existing CSV if present; otherwise create a simple CSV by scanning
    common real/fake directories under the image root.
    """
    if os.path.exists(csv_path):
        return csv_path

    rows = [["path", "label"]]
    real_dirs = []
    fake_dirs = []
    for dirpath, dirnames, _ in os.walk(img_root):
        for d in dirnames:
            low = d.lower()
            full = os.path.join(dirpath, d)
            if low in ("real", "reals", "original", "originals"):
                real_dirs.append(full)
            if low in ("fake", "fakes", "manipulated", "manipulations"):
                fake_dirs.append(full)

    def add_dir(d: str, label: int):
        for fname in os.listdir(d):
            ext = os.path.splitext(fname)[1].lower()
            if ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                rows.append([os.path.join(d, fname), label])

    for rd in real_dirs:
        add_dir(rd, 0)
    for fd in fake_dirs:
        add_dir(fd, 1)

    if len(rows) > 1:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(f"{r[0]},{r[1]}\n" if r[0] != "path" else "path,label\n")
    return csv_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-path", type=str, default=None, help="Root folder of image dataset (with real/ and fake/)")
    ap.add_argument("--val-csv", type=str, default=None, help="CSV to evaluate (path,label)")
    ap.add_argument("--weights", type=str, default="models/best_xception_temporal.pth", help="Weights to load")
    ap.add_argument("--backbone", type=str, default="xception")
    ap.add_argument("--temporal", type=str, default="lstm", choices=["lstm", "none"])
    ap.add_argument("--image-size", type=int, default=299)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--T", type=int, default=1, help="Frames per sample (1 for images)")
    args = ap.parse_args()

    device = (args.device or ("cuda" if torch.cuda.is_available() else "cpu")).lower()

    if not args.val_csv:
        if not args.img_path:
            raise SystemExit("Provide --val-csv or --img-path")
        # Try to locate CSV next to the image dataset
        csv_guess = os.path.join(args.img_path, "dataset.csv")
        args.val_csv = build_or_load_csv(args.img_path, csv_guess)

    if not os.path.exists(args.val_csv):
        raise SystemExit(f"CSV not found: {args.val_csv}")

    # Ensure there are both classes in CSV for meaningful accuracy
    try:
        df = pd.read_csv(args.val_csv)
        counts = df["label"].value_counts().to_dict()
        print("Label counts:", counts)
    except Exception:
        pass

    # Dataset and loader (image mode)
    val_ds = CSVMediaDataset(args.val_csv, root_dir=os.path.dirname(args.val_csv), media_type="image", T=args.T)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False)

    # Model (image mode; allow temporal if weights came from temporal training with T=1)
    temporal_flag = (args.temporal != "none")
    model = XceptionLSTM(backbone_name=args.backbone, temporal=temporal_flag).to(device)
    if args.weights and os.path.exists(args.weights):
        state = torch.load(args.weights, map_location=device)
        # strict=False to avoid head mismatches
        model.load_state_dict(state, strict=False)
        print(f"Loaded weights: {args.weights}")
    else:
        print("WARNING: weights file not found, evaluating random-initialized model.")

    metrics = eval_video_metrics(model, val_loader, device)
    print("================ IMAGE EVAL ================")
    print(f"Accuracy:  {metrics[1]*100:.2f}%")
    print(f"Precision: {metrics[2]:.3f}")
    print(f"Recall:    {metrics[3]:.3f}")
    print(f"F1:        {metrics[4]:.3f}")


if __name__ == "__main__":
    main()


