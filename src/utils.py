import os
import logging
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, accuracy_score, precision_score, recall_score, f1_score
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

def setup_logging():
    """Setup comprehensive logging configuration"""
    os.makedirs('logs', exist_ok=True)
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
    )
    simple_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Setup root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # File handler with detailed format
    file_handler = logging.FileHandler(
        f'logs/deepfake_detection_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(detailed_formatter)
    
    # Console handler with simple format
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def explore_dataset(path):
    """Comprehensive dataset exploration"""
    print(f"📁 Exploring: {path}")
    logger = logging.getLogger(__name__)
    logger.info(f"Exploring dataset at: {path}")
    
    if not os.path.exists(path):
        print("❌ Path does not exist!")
        logger.error(f"Path does not exist: {path}")
        return
        
    # Count files and directories
    total_files = 0
    total_dirs = 0
    file_types = {}
    
    for root, dirs, files in os.walk(path):
        level = root.replace(path, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}📂 {os.path.basename(root)}/")
        
        # Count files by type
        for file in files:
            total_files += 1
            ext = os.path.splitext(file)[1].lower()
            file_types[ext] = file_types.get(ext, 0) + 1
        
        total_dirs += len(dirs)
        
        sub_indent = ' ' * 2 * (level + 1)
        for d in dirs[:5]:  # Show first 5 directories
            print(f"{sub_indent}📁 {d}/")
        if len(dirs) > 5:
            print(f"{sub_indent}... and {len(dirs) - 5} more directories")
    
    print(f"\n📊 Dataset Summary:")
    print(f"   📁 Total directories: {total_dirs:,}")
    print(f"   📄 Total files: {total_files:,}")
    print(f"   📋 File types: {dict(sorted(file_types.items()))}")
    
    logger.info(f"Dataset exploration completed. Files: {total_files}, Directories: {total_dirs}")

def plot_training_history(history, save_path='outputs/plots/training_history.png'):
    """Create comprehensive training history plots"""
    print("📊 Creating training history plots...")
    logger = logging.getLogger(__name__)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Training History Analysis', fontsize=16, fontweight='bold')
    
    # Accuracy plot
    axes[0, 0].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2, color='blue')
    axes[0, 0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2, color='red')
    axes[0, 0].set_title('Model Accuracy', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[0, 1].plot(history.history['loss'], label='Training Loss', linewidth=2, color='blue')
    axes[0, 1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2, color='red')
    axes[0, 1].set_title('Model Loss', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Precision plot (if available)
    if 'precision' in history.history:
        axes[1, 0].plot(history.history['precision'], label='Training Precision', linewidth=2, color='green')
        axes[1, 0].plot(history.history['val_precision'], label='Validation Precision', linewidth=2, color='orange')
        axes[1, 0].set_title('Model Precision', fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Recall plot (if available)
    if 'recall' in history.history:
        axes[1, 1].plot(history.history['recall'], label='Training Recall', linewidth=2, color='green')
        axes[1, 1].plot(history.history['val_recall'], label='Validation Recall', linewidth=2, color='orange')
        axes[1, 1].set_title('Model Recall', fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    logger.info(f"Training history plots saved to: {save_path}")

def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path='outputs/plots/confusion_matrix.png'):
    """Create detailed confusion matrix visualization"""
    print("📊 Creating confusion matrix...")
    logger = logging.getLogger(__name__)
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names or ['Fake', 'Real'],
                yticklabels=class_names or ['Fake', 'Real'],
                cbar_kws={'label': 'Count'})
    
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    
    # Add percentage annotations
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j + 0.5, i + 0.7, f'({cm_percent[i, j]:.1f}%)',
                    ha='center', va='center', fontsize=10, color='red')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    logger.info(f"Confusion matrix saved to: {save_path}")

def plot_roc_curve(y_true, y_pred_proba, save_path='outputs/plots/roc_curve.png'):
    """Create ROC curve visualization"""
    print("📊 Creating ROC curve...")
    logger = logging.getLogger(__name__)
    
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    logger.info(f"ROC curve saved to: {save_path}")
    return roc_auc

def plot_precision_recall_curve(y_true, y_pred_proba, save_path='outputs/plots/pr_curve.png'):
    """Create Precision-Recall curve visualization"""
    print("📊 Creating Precision-Recall curve...")
    logger = logging.getLogger(__name__)
    
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, color='darkorange', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    logger.info(f"Precision-Recall curve saved to: {save_path}")
    return pr_auc

def save_results(metrics, model_path='models/deepfake_detector_final.h5'):
    """Save comprehensive results and metrics"""
    print("💾 Saving results...")
    logger = logging.getLogger(__name__)
    
    # Ensure output directories exist
    os.makedirs('outputs/plots', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Save metrics to JSON
    metrics_path = 'outputs/metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"✅ Results saved:")
    print(f"   📊 Metrics: {metrics_path}")
    print(f"   🤖 Model: {model_path}")
    
    logger.info(f"Results saved - Metrics: {metrics_path}, Model: {model_path}")

def create_performance_summary(y_true, y_pred, y_pred_proba, class_names=None):
    """Create comprehensive performance summary"""
    print("📈 Creating performance summary...")
    logger = logging.getLogger(__name__)
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    # ROC AUC
    roc_auc = plot_roc_curve(y_true, y_pred_proba)
    
    # PR AUC
    pr_auc = plot_precision_recall_curve(y_true, y_pred_proba)
    
    # Create summary
    summary = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc),
        'pr_auc': float(pr_auc)
    }
    
    print("\n🎯 PERFORMANCE SUMMARY")
    print("=" * 50)
    print(f"📊 Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"🎯 Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"🔍 Recall:     {recall:.4f} ({recall*100:.2f}%)")
    print(f"⚖️ F1-Score:   {f1:.4f} ({f1*100:.2f}%)")
    print(f"📈 ROC AUC:    {roc_auc:.4f}")
    print(f"📉 PR AUC:     {pr_auc:.4f}")
    
    # Compare with paper results
    paper_accuracy = 0.9968
    paper_precision = 0.976
    paper_recall = 0.9698
    
    print(f"\n📚 COMPARISON WITH PAPER RESULTS")
    print("=" * 50)
    print(f"📊 Accuracy:  {accuracy:.4f} vs {paper_accuracy:.4f} (Δ: {accuracy-paper_accuracy:+.4f})")
    print(f"🎯 Precision: {precision:.4f} vs {paper_precision:.4f} (Δ: {precision-paper_precision:+.4f})")
    print(f"🔍 Recall:     {recall:.4f} vs {paper_recall:.4f} (Δ: {recall-paper_recall:+.4f})")
    
    logger.info(f"Performance summary created - Accuracy: {accuracy:.4f}")
    
    return summary

def _bce_focal_loss_with_logits(logits, targets, alpha=0.25, gamma=2.0, smoothing=0.0):
    if smoothing and smoothing > 0.0:
        targets = targets * (1.0 - smoothing) + 0.5 * smoothing
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    p = torch.sigmoid(logits)
    p_t = p * targets + (1 - p) * (1 - targets)
    if alpha is not None:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    else:
        alpha_t = 1.0
    loss = alpha_t * (1 - p_t).pow(gamma) * bce
    return loss.mean()

def train_one_epoch(model, dataloader, optimizer, device, *, loss_type='bce', focal_alpha=0.25, focal_gamma=2.0, label_smoothing=0.0):
    """Train model for one epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    criterion = nn.BCEWithLogitsLoss()
    
    pbar = tqdm(dataloader, desc="Training")
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        if loss_type == 'focal':
            loss = _bce_focal_loss_with_logits(output, target, alpha=focal_alpha, gamma=focal_gamma, smoothing=label_smoothing)
        else:
            if label_smoothing and label_smoothing > 0.0:
                target = target * (1.0 - label_smoothing) + 0.5 * label_smoothing
            loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = (torch.sigmoid(output) > 0.5).float()
        correct += (pred == target).sum().item()
        total += target.size(0)
        
        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{100. * correct / total:.2f}%'
        })
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    
    return avg_loss, accuracy

def evaluate(model, dataloader, device, *, loss_type='bce', focal_alpha=0.25, focal_gamma=2.0, label_smoothing=0.0):
    """Evaluate model on validation set"""
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_targets = []
    
    criterion = nn.BCEWithLogitsLoss()
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            if loss_type == 'focal':
                loss = _bce_focal_loss_with_logits(output, target, alpha=focal_alpha, gamma=focal_gamma, smoothing=label_smoothing)
            else:
                if label_smoothing and label_smoothing > 0.0:
                    target = target * (1.0 - label_smoothing) + 0.5 * label_smoothing
                loss = criterion(output, target)
            total_loss += loss.item()
            
            pred = torch.sigmoid(output)
            all_predictions.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(dataloader)
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    
    # Calculate binary predictions
    binary_preds = (all_predictions > 0.5).astype(int)
    
    # Calculate metrics
    accuracy = accuracy_score(all_targets, binary_preds)
    precision = precision_score(all_targets, binary_preds, zero_division=0)
    recall = recall_score(all_targets, binary_preds, zero_division=0)
    f1 = f1_score(all_targets, binary_preds, zero_division=0)
    
    return avg_loss, accuracy, precision, recall, f1