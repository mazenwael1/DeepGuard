import kagglehub
import os
import argparse
import torch
import pandas as pd
from torch.utils.data import ConcatDataset, DataLoader
from src.data_loader import CSVMediaDataset
from src.model import XceptionLSTM
from src.utils import train_one_epoch, evaluate
import logging
from datetime import datetime

def setup_logging():
    """Setup logging configuration"""
    os.makedirs('logs', exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'logs/deepfake_detection_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def download_datasets():
    """Download both image and video datasets from Kaggle with retry logic"""
    print("Downloading datasets from Kaggle...")
    logger = logging.getLogger(__name__)
    
    img_path = None
    vid_path = None
    
    # Try to download image dataset
    try:
        print("Downloading image dataset (140k real and fake faces)...")
        print("This may take several minutes due to the large file size (3.75GB)...")
        img_path = kagglehub.dataset_download("xhlulu/140k-real-and-fake-faces")
        print(f"[SUCCESS] Image dataset downloaded to: {img_path}")
        logger.info(f"Image dataset downloaded to: {img_path}")
    except Exception as e:
        print(f"[WARNING] Failed to download image dataset: {e}")
        print("Continuing with video dataset only...")
        logger.warning(f"Failed to download image dataset: {e}")
    
    # Try to download video dataset
    try:
        print("Downloading video dataset (DFD)...")
        vid_path = kagglehub.dataset_download("sanikatiwarekar/deep-fake-detection-dfd-entire-original-dataset")
        print(f"[SUCCESS] Video dataset downloaded to: {vid_path}")
        logger.info(f"Video dataset downloaded to: {vid_path}")
    except Exception as e:
        print(f"[WARNING] Failed to download video dataset: {e}")
        logger.warning(f"Failed to download video dataset: {e}")
    
    # Check if we have at least one dataset
    if img_path is None and vid_path is None:
        print("[ERROR] Failed to download both datasets!")
        print("Please check your internet connection and try again.")
        return None, None
    elif img_path is None:
        print("[SUCCESS] Video dataset available, will train on video data only")
    elif vid_path is None:
        print("[SUCCESS] Image dataset available, will train on image data only")
    else:
        print("[SUCCESS] Both datasets available, will train on mixed data")
    
    return img_path, vid_path

def create_csv_files(img_path, vid_path):
    """Create CSV files for the datasets"""
    print("Creating CSV files for datasets...")
    logger = logging.getLogger(__name__)
    
    img_csv_path = None
    vid_csv_path = None
    
    # Create CSV for image dataset if path provided
    if img_path is not None:
        img_csv_path = os.path.join(img_path, 'dataset.csv')
        if not os.path.exists(img_csv_path):
            print("Creating CSV for image dataset...")
            
            # Find real and fake directories
            real_dir = None
            fake_dir = None
            
            for root, dirs, files in os.walk(img_path):
                if 'real' in dirs and 'fake' in dirs:
                    real_dir = os.path.join(root, 'real')
                    fake_dir = os.path.join(root, 'fake')
                    break
            
            if real_dir and fake_dir:
                # Create CSV entries
                entries = []
                
                # Add real images
                for img_file in os.listdir(real_dir):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        entries.append({
                            'path': os.path.join('real', img_file),
                            'label': 0  # 0 for real
                        })
                
                # Add fake images
                for img_file in os.listdir(fake_dir):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        entries.append({
                            'path': os.path.join('fake', img_file),
                            'label': 1  # 1 for fake
                        })
                
                # Create DataFrame and save
                df = pd.DataFrame(entries)
                df.to_csv(img_csv_path, index=False)
                print(f"[SUCCESS] Image CSV created with {len(df)} entries")
                logger.info(f"Image CSV created with {len(df)} entries")
            else:
                print("[WARNING] Could not find real/fake directories in image dataset")
        else:
            print("[SUCCESS] Image CSV already exists")
    
    # Create CSV for video dataset if path provided
    if vid_path is not None:
        vid_csv_path = os.path.join(vid_path, 'dataset.csv')
        if not os.path.exists(vid_csv_path):
            print("Creating CSV for video dataset...")
            
            # Find video directories (support common folder aliases)
            entries = []
            real_aliases = ['DFD_original sequences', 'real', 'REAL', 'Real', 'original', 'Original']
            fake_aliases = ['DFD_manipulated_sequences', 'fake', 'FAKE', 'Fake', 'manipulated', 'Manipulated']

            for root_dir, dirs, files in os.walk(vid_path):
                for alias in real_aliases:
                    if alias in dirs:
                        rdir = os.path.join(root_dir, alias)
                        for vid_file in os.listdir(rdir):
                            if vid_file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                                rel = os.path.relpath(os.path.join(rdir, vid_file), vid_path)
                                entries.append({'path': rel, 'label': 0})
                for alias in fake_aliases:
                    if alias in dirs:
                        fdir = os.path.join(root_dir, alias)
                        for vid_file in os.listdir(fdir):
                            if vid_file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                                rel = os.path.relpath(os.path.join(fdir, vid_file), vid_path)
                                entries.append({'path': rel, 'label': 1})
            
            if entries:
                df = pd.DataFrame(entries)
                df.to_csv(vid_csv_path, index=False)
                print(f"[SUCCESS] Video CSV created with {len(df)} entries")
                logger.info(f"Video CSV created with {len(df)} entries")
            else:
                print("[WARNING] Could not find video files in video dataset")
        else:
            print("[SUCCESS] Video CSV already exists")
    
    return img_csv_path, vid_csv_path

def split_dataset(csv_path, train_ratio=0.8):
    """Split dataset into train and validation"""
    df = pd.read_csv(csv_path)
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Split into train and validation
    train_size = int(len(df) * train_ratio)
    train_df = df[:train_size]
    val_df = df[train_size:]
    
    # Save splits
    train_path = csv_path.replace('.csv', '_train.csv')
    val_path = csv_path.replace('.csv', '_val.csv')
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    
    print(f"Dataset split: {len(train_df)} train, {len(val_df)} validation")
    
    return train_path, val_path

def run_mixed_training(
    img_path=None,
    vid_path=None,
    T=16,
    batch_size=4,
    epochs=10,
    lr=1e-4,
    max_train_samples_per_source=None,
    max_val_samples_per_source=None,
    freeze_backbone=False,
    num_workers=4,
):
    """Run training with mixed image and video datasets"""
    print("DEEPFAKE DETECTION SYSTEM - MIXED DATASET TRAINING")
    print("=" * 60)
    
    # Setup logging
    logger = setup_logging()
    logger.info("Starting mixed dataset training")
    
    # Download datasets only if neither path is provided
    if img_path is None and vid_path is None:
        img_path, vid_path = download_datasets()
        if img_path is None and vid_path is None:
            print("[ERROR] Failed to download any datasets")
            return None, None
    
    # Create CSV files for available datasets
    img_csv = None
    vid_csv = None
    
    if img_path is not None:
        img_csv, _ = create_csv_files(img_path, None)
    if vid_path is not None:
        _, vid_csv = create_csv_files(None, vid_path)
    
    # Setup device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    logger.info(f"Using device: {device}")
    
    # Create datasets based on what's available
    print("Creating datasets...")
    train_datasets = []
    val_datasets = []
    
    if img_csv is not None:
        # Split image dataset
        img_train_csv, img_val_csv = split_dataset(img_csv)
        img_train = CSVMediaDataset(img_train_csv, root_dir=img_path, media_type='image', T=T)
        img_val = CSVMediaDataset(img_val_csv, root_dir=img_path, media_type='image', T=T)
        train_datasets.append(img_train)
        val_datasets.append(img_val)
        print(f"[SUCCESS] Image dataset: {len(img_train)} train, {len(img_val)} validation samples")
    
    if vid_csv is not None:
        # Split video dataset
        vid_train_csv, vid_val_csv = split_dataset(vid_csv)
        vid_train = CSVMediaDataset(vid_train_csv, root_dir=vid_path, media_type='video', T=T)
        vid_val = CSVMediaDataset(vid_val_csv, root_dir=vid_path, media_type='video', T=T)
        train_datasets.append(vid_train)
        val_datasets.append(vid_val)
        print(f"[SUCCESS] Video dataset: {len(vid_train)} train, {len(vid_val)} validation samples")
    
    if not train_datasets:
        print("[ERROR] No datasets available for training")
        return None, None
    
    # Combine datasets
    train_ds = ConcatDataset(train_datasets)
    val_ds = ConcatDataset(val_datasets)
    
    print(f"Training samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")
    logger.info(f"Training samples: {len(train_ds)}, Validation samples: {len(val_ds)}")
    
    # Create data loaders
    # Optionally downsample datasets for fast mode
    if max_train_samples_per_source is not None:
        # ConcatDataset contains two datasets in typical mixed mode; slice uniformly from each if possible
        # As a simple approach, we cap overall length
        from torch.utils.data import Subset
        total_len = len(train_ds)
        cap = min(max_train_samples_per_source * max(1, len(getattr(train_ds, 'datasets', []))), total_len)
        train_ds = Subset(train_ds, list(range(cap)))
    if max_val_samples_per_source is not None:
        from torch.utils.data import Subset
        total_len_v = len(val_ds)
        cap_v = min(max_val_samples_per_source * max(1, len(getattr(val_ds, 'datasets', []))), total_len_v)
        val_ds = Subset(val_ds, list(range(cap_v)))

    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_ld = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    # Create model
    print("Creating model...")
    model = XceptionLSTM().to(device)
    if freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Create output directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs/plots', exist_ok=True)
    os.makedirs('outputs/checkpoints', exist_ok=True)
    
    print(f"Starting training for {epochs} epochs...")
    logger.info(f"Starting training for {epochs} epochs")
    
    best_val_acc = 0.0
    
    for e in range(epochs):
        print(f"\nEpoch {e+1}/{epochs}")
        
        # Training
        tl, ta = train_one_epoch(model, train_ld, opt, device)
        
        # Validation
        vl, va, p, r, f1 = evaluate(model, val_ld, device)
        
        print(f'Epoch {e+1} | Train Loss: {tl:.4f} | Train Acc: {ta:.4f} | Val Loss: {vl:.4f} | Val Acc: {va:.4f}')
        print(f'Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f}')
        
        logger.info(f'Epoch {e+1} - Train: {tl:.4f}/{ta:.4f} | Val: {vl:.4f}/{va:.4f} | P: {p:.4f} R: {r:.4f} F1: {f1:.4f}')
        
        # Save best model
        if va > best_val_acc:
            best_val_acc = va
            torch.save(model.state_dict(), 'models/best_model.pth')
            print(f"New best model saved with validation accuracy: {va:.4f}")
            logger.info(f"New best model saved with validation accuracy: {va:.4f}")
    
    print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.4f}")
    logger.info(f"Training completed! Best validation accuracy: {best_val_acc:.4f}")
    
    return model, best_val_acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fast', action='store_true', help='Enable fast mode: small subsets, freeze backbone, fewer frames')
    parser.add_argument('--train-cap', type=int, default=None, help='Max train samples per source dataset')
    parser.add_argument('--val-cap', type=int, default=None, help='Max val samples per source dataset')
    parser.add_argument('--freeze-backbone', action='store_true')
    parser.add_argument('--img-path', type=str, default=None, help='Path to an image dataset root (with real/fake)')
    parser.add_argument('--vid-path', type=str, default=None, help='Path to a video dataset root (supports DFD or real/fake)')
    args = parser.parse_args()

    # Fast mode presets
    if args.fast:
        os.environ['IMG_SIZE'] = '160'
        if args.frames > 8:
            args.frames = 8
        if args.batch_size < 8:
            args.batch_size = 8
        if args.workers < 0:
            args.workers = 0
        if args.train_cap is None:
            args.train_cap = 1000
        if args.val_cap is None:
            args.val_cap = 250
        args.freeze_backbone = True

    result = run_mixed_training(
        img_path=args.img_path,
        vid_path=args.vid_path,
        T=args.frames,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        max_train_samples_per_source=args.train_cap,
        max_val_samples_per_source=args.val_cap,
        freeze_backbone=args.freeze_backbone,
        num_workers=args.workers,
    )

    if result is not None:
        model, best_acc = result
        print(f"\n[SUCCESS] Training completed successfully!")
        print(f"Best validation accuracy: {best_acc:.4f}")
    else:
        print("\n[ERROR] Training failed. Please check the logs for details.")
