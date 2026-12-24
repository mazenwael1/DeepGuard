import os, cv2, torch, numpy as np, pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
try:
    from facenet_pytorch import MTCNN
except Exception:
    MTCNN = None

IMG_SIZE = 299
# ImageNet normalization for Xception
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

img_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

def sample_uniform_indices(n_frames, T):
    return np.linspace(0, max(n_frames-1, 0), T).astype(int)

def read_video_frames(path, T, transform=None):
    cap = cv2.VideoCapture(path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idxs = sample_uniform_indices(total if total>0 else T, T)
    for i, want in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(want))
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if transform is None:
            frames.append(img_tf(frame))
        else:
            frames.append(transform(frame))
    cap.release()
    if len(frames) == 0:  # fallback for short/corrupt videos
        dummy = torch.zeros(3, IMG_SIZE, IMG_SIZE)
        frames = [dummy for _ in range(T)]
    elif len(frames) < T:
        frames = frames + [frames[-1].clone() for _ in range(T-len(frames))]
    return torch.stack(frames, dim=0)  # (T, 3, 299, 299)

class CSVMediaDataset(Dataset):
    """
    CSV format: path,label
    media_type: 'image' (single frame per row) or 'video' (uniformly sample T frames)
    """
    def __init__(self, csv_file, root_dir="", media_type="video", T=16, transform=None, face_crop=False, face_margin=0.2):
        self.root = root_dir
        self.media_type = media_type
        self.T = T
        self.samples = []
        self.transform = transform if transform is not None else img_tf
        self.face_crop = face_crop and (self.media_type == "image") and (MTCNN is not None)
        self.face_margin = face_margin
        self.mtcnn = MTCNN(keep_all=False, device='cpu') if self.face_crop else None
        df = pd.read_csv(csv_file)
        # Build sample list; keep files that exist (avoid heavy decode checks)
        for _, row in df.iterrows():
            p = row['path'] if 'path' in df.columns else row[0]
            y = int(row['label'] if 'label' in df.columns else row[1])
            full = p if os.path.isabs(p) else os.path.join(self.root, p)
            if os.path.isfile(full):
                self.samples.append((full, y))

        # Class counts for sampling
        self.class_counts = {0: 0, 1: 0}
        for _, y in self.samples:
            if y in self.class_counts:
                self.class_counts[y] += 1
            else:
                self.class_counts[y] = 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        full, y = self.samples[idx]
        if self.media_type == "image":
            img = cv2.imread(full, cv2.IMREAD_COLOR)
            if img is None:
                # fallback to zeros to keep length consistent
                img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Face crop if enabled
            if self.mtcnn is not None:
                pil = Image.fromarray(img)
                boxes, probs = self.mtcnn.detect(pil)
                if boxes is not None and len(boxes) > 0:
                    x1, y1, x2, y2 = boxes[0]
                    h, w = img.shape[:2]
                    mx = int(self.face_margin * (x2 - x1))
                    my = int(self.face_margin * (y2 - y1))
                    x1 = max(0, int(x1) - mx)
                    y1 = max(0, int(y1) - my)
                    x2 = min(w, int(x2) + mx)
                    y2 = min(h, int(y2) + my)
                    if x2 > x1 and y2 > y1:
                        img = img[y1:y2, x1:x2, :]
                else:
                    # center square crop fallback
                    h, w = img.shape[:2]
                    m = min(h, w)
                    ys = (h - m) // 2
                    xs = (w - m) // 2
                    img = img[ys:ys+m, xs:xs+m, :]
            clip = self.transform(img).unsqueeze(0)  # single frame for image mode
        else:
            clip = read_video_frames(full, self.T, transform=self.transform)
        return clip, torch.tensor(y, dtype=torch.float32)
