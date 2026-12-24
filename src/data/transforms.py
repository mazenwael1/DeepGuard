import torch
import torchvision.transforms as T
from PIL import Image
import cv2
try:
    # Optional dependency; code should run without facenet_pytorch installed
    from facenet_pytorch import MTCNN  # type: ignore
except Exception:
    MTCNN = None


def get_image_transform(image_size: int, mean, std):
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


class FaceAligner:
    def __init__(self, image_size: int = 299, margin: int = 20, use_mtcnn: bool = True, fallback_center_crop: bool = True):
        self.image_size = image_size
        self.margin = margin
        self.fallback_center_crop = fallback_center_crop
        use_mtcnn_final = use_mtcnn and (MTCNN is not None)
        self.mtcnn = MTCNN(image_size=image_size, margin=margin) if use_mtcnn_final else None

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.mtcnn is None:
            return img.resize((self.image_size, self.image_size))

        aligned = self.mtcnn(img, return_prob=False)
        if aligned is None:
            if not self.fallback_center_crop:
                return img.resize((self.image_size, self.image_size))
            # center crop fallback
            w, h = img.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            img = img.crop((left, top, left + side, top + side)).resize((self.image_size, self.image_size))
            return img
        # aligned is tensor [3,H,W] 0..1; convert back to PIL for uniform downstream
        aligned = (aligned.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(aligned)


class HaarFaceAligner:
    def __init__(self, image_size: int = 299, margin_ratio: float = 0.2, cascade_name: str = "haarcascade_frontalface_default.xml", fallback_center_crop: bool = True):
        self.image_size = image_size
        self.margin_ratio = margin_ratio
        self.fallback_center_crop = fallback_center_crop
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + cascade_name)

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = img.convert('RGB')
        arr = __import__('numpy').array(rgb)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, flags=cv2.CASCADE_SCALE_IMAGE)
        if faces is None or len(faces) == 0:
            if not self.fallback_center_crop:
                return rgb.resize((self.image_size, self.image_size))
            w, h = rgb.size
            m = min(w, h)
            xs = (w - m) // 2
            ys = (h - m) // 2
            return rgb.crop((xs, ys, xs + m, ys + m)).resize((self.image_size, self.image_size))

        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        mx = int(self.margin_ratio * w)
        my = int(self.margin_ratio * h)
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(arr.shape[1], x + w + mx)
        y2 = min(arr.shape[0], y + h + my)
        cropped = arr[y1:y2, x1:x2]
        if cropped.size == 0:
            return rgb.resize((self.image_size, self.image_size))
        cropped = cv2.resize(cropped, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        return Image.fromarray(cropped)





