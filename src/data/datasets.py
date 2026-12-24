import os
import cv2
import torch
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
from .transforms import get_image_transform, FaceAligner
from .video_frame_sampler import sample_indices


class ImageFolderDataset(Dataset):
    def __init__(self, root: str, transform, face_aligner: FaceAligner | None = None):
        self.samples = []
        self.transform = transform
        self.face_aligner = face_aligner
        for cls, label in [("real", 0), ("fake", 1)]:
            d = os.path.join(root, cls)
            if not os.path.isdir(d):
                continue
            for f in os.listdir(d):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(d, f), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        p, y = self.samples[idx]
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            # fallback blank tensor
            x = torch.zeros(3, self.transform.transforms[0].size[0], self.transform.transforms[0].size[1])
            return x, torch.tensor(float(y))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img)
        if self.face_aligner is not None:
            pil = self.face_aligner(pil)
        x = self.transform(pil)
        return x, torch.tensor(float(y))


class VideoFolderDataset(Dataset):
    def __init__(self, root: str, transform, T: int = 32, sampling: str = "uniform", face_aligner: FaceAligner | None = None, seed: int = 42):
        self.samples = []
        self.transform = transform
        self.T = T
        self.sampling = sampling
        self.face_aligner = face_aligner
        self.rng = None if seed is None else __import__("numpy").random.RandomState(seed)

        # Support multiple common layouts:
        # - DFD: "DFD_original sequences" (real), "DFD_manipulated_sequences" (fake)
        # - Generic: "real" (real), "fake" (fake) in any casing
        real_dirnames = [
            "DFD_original sequences", "real", "REAL", "Real", "original", "Original"
        ]
        fake_dirnames = [
            "DFD_manipulated_sequences", "fake", "FAKE", "Fake", "manipulated", "Manipulated"
        ]

        # Search breadth-first for known class folders
        for root_dir, dirs, files in os.walk(root):
            for cls_name, label in [
                (real_dirnames, 0),
                (fake_dirnames, 1),
            ]:
                for alias in cls_name:
                    if alias in dirs:
                        d = os.path.join(root_dir, alias)
                        for f in os.listdir(d):
                            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                                self.samples.append((os.path.join(d, f), label))

        # If no class folders found but videos are directly under root, try inferring from filename
        if not self.samples:
            for f in os.listdir(root):
                if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                    label = 1 if "fake" in f.lower() else 0
                    self.samples.append((os.path.join(root, f), label))

    def __len__(self):
        return len(self.samples)

    def _read_frame(self, cap, idx: int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            return None
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(frame)
        if self.face_aligner is not None:
            pil = self.face_aligner(pil)
        return self.transform(pil)

    def __getitem__(self, idx: int):
        p, y = self.samples[idx]
        cap = cv2.VideoCapture(p)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idxs = sample_indices(total if total > 0 else self.T, self.T, self.sampling, self.rng)
        frames = []
        for k in idxs:
            x = self._read_frame(cap, int(k))
            if x is None:
                # fallback
                x = torch.zeros(3, self.transform.transforms[0].size[0], self.transform.transforms[0].size[1])
            frames.append(x)
        cap.release()
        clip = torch.stack(frames, dim=0)  # (T,3,H,W)
        return clip, torch.tensor(float(y))





