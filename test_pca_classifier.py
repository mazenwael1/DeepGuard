import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import cv2
from PIL import Image
from tqdm import tqdm
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib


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
        return f


def gradcam_heatmap(model_backbone: models.mobilenet_v2, img_tensor: torch.Tensor) -> np.ndarray:
    feats = None
    grads = None

    def f_hook(module, inp, out):
        nonlocal feats
        feats = out

    def b_hook(module, grad_in, grad_out):
        nonlocal grads
        grads = grad_out[0]

    target_layer = model_backbone.features[-1]
    handle_f = target_layer.register_forward_hook(f_hook)
    handle_b = target_layer.register_backward_hook(b_hook)

    model_backbone.zero_grad()
    out = model_backbone(img_tensor)
    score = out.mean()
    score.backward()

    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * feats).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)
    cam = cam.squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() + 1e-6)

    handle_f.remove()
    handle_b.remove()
    return cam


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features-val', type=str, default='features/val_mobilenetv2_5f.npz')
    parser.add_argument('--pipeline', type=str, default='models/pca_logreg_pipeline.joblib')
    parser.add_argument('--weights', type=str, default='models/best_lightweight.pth')
    args = parser.parse_args()

    assert os.path.exists(args.features_val), f"missing {args.features_val}"
    assert os.path.exists(args.pipeline), f"missing {args.pipeline}"
    assert os.path.exists(args.weights), f"missing {args.weights}"

    va = np.load(args.features_val)
    Xva, yva = va['X'], va['y']

    pipe = joblib.load(args.pipeline)
    yhat = pipe.predict(Xva)

    acc = accuracy_score(yva, yhat)
    prec = precision_score(yva, yhat, zero_division=0)
    rec = recall_score(yva, yhat, zero_division=0)
    f1 = f1_score(yva, yhat, zero_division=0)
    cm = confusion_matrix(yva, yhat)

    print("================ PCA+LR TEST (VAL SPLIT) ================")
    print(f"Accuracy:  {acc*100:.2f}%")
    print(f"Precision: {prec:.3f}")
    print(f"Recall:    {rec:.3f}")
    print(f"F1:        {f1:.3f}")
    print(cm)

    # SHAP on PCA space (fast) with new masker API
    try:
        import shap
        print("Generating SHAP values on PCA features (subset)...")
        pca = pipe.named_steps['pca']
        scaler = pipe.named_steps['scaler']
        clf = pipe.named_steps['clf']
        Z = pca.transform(scaler.transform(Xva[:256]))
        masker = shap.maskers.Independent(Z)
        explainer = shap.Explainer(clf, masker, algorithm='linear')
        sv = explainer(Z)
        os.makedirs('outputs/xai', exist_ok=True)
        shap.summary_plot(sv.values, Z, show=False)
        import matplotlib.pyplot as plt
        plt.tight_layout()
        plt.savefig('outputs/xai/shap_pca_summary.png', dpi=150)
        plt.close()
        print("Saved SHAP summary to outputs/xai/shap_pca_summary.png")
    except Exception as e:
        print("SHAP not available or failed:", str(e))

    # Grad-CAM on a few validation videos (visual sanity check)
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        lm = LightweightModel()
        lm.load_state_dict(torch.load(args.weights, map_location=device))
        lm.to(device)
        lm.eval()
        back = lm.backbone
        tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        vid_path = os.path.join(os.path.expanduser("~"), ".cache", "kagglehub", "datasets", "ucimachinelearning", "deep-fake-detection-cropped-dataset", "versions", "1")
        csv_path = os.path.join(vid_path, 'dataset.csv')
        df = pd.read_csv(csv_path).sample(frac=1, random_state=42).reset_index(drop=True)
        val_df = df[int(len(df)*0.85):][:8]

        os.makedirs('outputs/xai', exist_ok=True)
        for i, row in val_df.iterrows():
            cap = cv2.VideoCapture(row['path'])
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, total//2 if total>0 else 0)
            ok, frame = cap.read(); cap.release()
            if not ok or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            x = tf(pil).unsqueeze(0).to(device)
            cam = gradcam_heatmap(back, x)
            cam = (cam * 255).astype(np.uint8)
            cam = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]))
            heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
            overlay = (0.4*heatmap + 0.6*cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)).astype(np.uint8)
            outp = f"outputs/xai/gradcam_{os.path.basename(row['path']).split('.')[0]}_{row['label']}.jpg"
            cv2.imwrite(outp, overlay)
        print("Saved Grad-CAM overlays to outputs/xai/")
    except Exception as e:
        print("Grad-CAM generation failed:", str(e))


if __name__ == '__main__':
    main()
