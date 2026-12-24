# DeepGuard: Multimodal Deepfake Detection

My bachelor thesis in Computer Science at the German International University (GIU), 2026.

DeepGuard classifies videos and images as real or fake. The best version combines two models and reaches **90.60% accuracy** on held-out test videos.

## How it works

1. Frames are sampled from each video, with optional face alignment.
2. A ConvNeXt-Tiny network reads each frame, and an LSTM reads the frames in order.
3. A second model takes EfficientNet-B0 features, reduces them with PCA and classifies them with logistic regression.
4. The final score is 60% from the first model and 40% from the second.

## Results

| Model | Tested on | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| **Ensemble: ConvNeXt-Tiny + LSTM and EfficientNet-B0 + PCA** | test videos | **90.60%** | 0.912 | 0.887 | 0.900 |
| ConvNeXt-Tiny + LSTM | test videos | 84.93% | 0.869 | 0.804 | 0.835 |
| EfficientNet-B0 + PCA + logistic regression | validation videos | 83.00% | 0.837 | 0.820 | 0.828 |
| Xception + LSTM (baseline) | test videos | 71.08% | 0.685 | 0.723 | 0.704 |
| Xception, single images | validation images | 80.49% | 0.838 | 0.757 | 0.795 |

The test videos are a stratified 30% held-out split. Rows tested on validation data are not directly comparable with the others.

I also tested the ConvNeXt-Tiny + LSTM model against adversarial changes to the input (FGSM). See `adversarial_eval.py`.

## Dataset

[Deep Fake Detection (cropped)](https://www.kaggle.com/datasets/ucimachinelearning/deep-fake-detection-cropped-dataset) from Kaggle, 3,293 videos. The dataset and trained weights are not stored in this repository.

## How to run

```bash
pip install -r requirements.txt
python scripts/get_dataset.py
```

Train the video model. Each CSV needs the columns `path` and `label`.

```bash
python xception_temporal.py --csv train.csv --val-csv val.csv --backbone convnext_tiny --image-size 224 --T 16 --epochs 20 --amp
```

Train the second model:

```bash
python feature_extract.py --backbone efficientnet_b0 --frames 8
python train_pca_classifier.py --features-train features/train_efficientnet_b0_8f.npz --features-val features/val_efficientnet_b0_8f.npz --pca-var 0.99
```

Evaluate both together:

```bash
python evaluate_ensemble.py --val-csv test.csv --backbone convnext_tiny --image-size 192 --T 12 --face-align none --alpha 0.6
```

## Main files

- `src/`: models, data loading and training code
- `xception_temporal.py`: trains the video model
- `feature_extract.py` and `train_pca_classifier.py`: build the second model
- `evaluate_ensemble.py`: combines both models and prints the results
- `test_pca_classifier.py`: explains predictions with SHAP and Grad-CAM
- `scripts/generate_curves.py`: draws ROC and precision-recall curves

## Tools

Python, PyTorch, timm, scikit-learn, OpenCV
