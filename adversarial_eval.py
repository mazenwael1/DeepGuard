import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.model import XceptionLSTM
from xception_temporal import VideoSequenceDataset, build_temporal_model, compute_metrics


def clamp_normalized(x, mean, std):
    pixel_min = ((0.0 - mean) / std).view(1, 1, 3, 1, 1).to(x.device)
    pixel_max = ((1.0 - mean) / std).view(1, 1, 3, 1, 1).to(x.device)
    return torch.max(torch.min(x, pixel_max), pixel_min)


def fgsm_attack(model, x, y, eps, loss_fn):
    x_adv = x.clone().detach().requires_grad_(True)
    logits = model(x_adv)
    loss = loss_fn(logits, y)
    grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False, allow_unused=True)[0]
    if grad is None:
        grad = torch.zeros_like(x_adv)
    adv = x_adv + eps * grad.sign()
    return adv.detach()


def pgd_attack(model, x, y, eps, alpha, steps, loss_fn):
    x_adv = x.clone().detach()
    x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss = loss_fn(logits, y)
        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False, allow_unused=True)[0]
        if grad is None:
            grad = torch.zeros_like(x_adv)
        x_adv = x_adv + alpha * grad.sign()
        delta = torch.clamp(x_adv - x, min=-eps, max=eps)
        x_adv = (x + delta).detach()
    return x_adv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, required=True)
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--attack', type=str, default='fgsm', choices=['fgsm', 'pgd'])
    parser.add_argument('--epsilon', type=float, default=4/255)
    parser.add_argument('--alpha', type=float, default=1/255, help='Step size for PGD')
    parser.add_argument('--steps', type=int, default=10, help='Number of PGD steps')
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--T', type=int, default=16)
    parser.add_argument('--face-align', type=str, default='haar', choices=['none', 'haar', 'mtcnn'])
    parser.add_argument('--backbone', type=str, default='convnext_tiny')
    parser.add_argument('--temporal', type=str, default='lstm')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    device = (args.device or ('cuda' if torch.cuda.is_available() else 'cpu')).lower()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)

    ds = VideoSequenceDataset(args.csv, T=args.T, image_size=args.image_size,
                              mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
                              face_align=args.face_align, frame_mode=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=False)

    model, temporal = build_temporal_model(args.temporal, args.backbone, 512, 1, False, device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    loss_fn = nn.BCEWithLogitsLoss()

    all_probs = []
    all_labels = []

    pbar = tqdm(loader, desc=f"Adversarial ({args.attack})", ncols=100)
    for clips, y, _ in pbar:
        if temporal == '3dcnn':
            x = clips.permute(0, 2, 1, 3, 4).to(device)
        else:
            x = clips.to(device)
        target = y.to(device)

        eps = args.epsilon
        if args.attack == 'fgsm':
            adv = fgsm_attack(model, x, target, eps, loss_fn)
        else:
            adv = pgd_attack(model, x, target, eps, args.alpha, args.steps, loss_fn)

        adv = clamp_normalized(adv, mean, std)

        with torch.no_grad():
            logits = model(adv) if temporal != '3dcnn' else model(adv).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())

    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0).astype(np.int64)
    metrics = compute_metrics(y_true, y_prob)

    print("================ ADVERSARIAL EVAL ================")
    print(f"Attack: {args.attack.upper()} | epsilon={args.epsilon:.5f}")
    if args.attack == 'pgd':
        print(f"Steps: {args.steps} | alpha={args.alpha:.5f}")
    print(f"Accuracy:  {metrics['acc']*100:.2f}%")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall:    {metrics['recall']:.3f}")
    print(f"F1:        {metrics['f1']:.3f}")


if __name__ == "__main__":
    main()


