import os
import argparse
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features-train', type=str, default='features/train_mobilenetv2_5f.npz')
    parser.add_argument('--features-val', type=str, default='features/val_mobilenetv2_5f.npz')
    parser.add_argument('--pca-var', type=float, default=0.95)
    args = parser.parse_args()

    assert os.path.exists(args.features_train), f"missing {args.features_train}"
    assert os.path.exists(args.features_val), f"missing {args.features_val}"

    tr = np.load(args.features_train)
    va = np.load(args.features_val)
    Xtr, ytr = tr['X'], tr['y']
    Xva, yva = va['X'], va['y']

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=args.pca_var, svd_solver='full')),
        ('clf', LogisticRegression(max_iter=2000, class_weight='balanced')),
    ])

    param_grid = {
        'clf__C': [0.1, 0.5, 1.0, 2.0, 5.0],
        'clf__penalty': ['l2'],
        'clf__solver': ['lbfgs'],
    }

    gs = GridSearchCV(pipe, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1)
    gs.fit(Xtr, ytr)

    best = gs.best_estimator_
    os.makedirs('models', exist_ok=True)
    out_path = 'models/pca_logreg_pipeline.joblib'
    joblib.dump(best, out_path)

    yva_pred = best.predict(Xva)
    acc = accuracy_score(yva, yva_pred)
    prec = precision_score(yva, yva_pred, zero_division=0)
    rec = recall_score(yva, yva_pred, zero_division=0)
    f1 = f1_score(yva, yva_pred, zero_division=0)

    print("================ PCA+LR VALIDATION ================")
    print(f"Val Accuracy:  {acc*100:.2f}%")
    print(f"Precision:     {prec:.3f}")
    print(f"Recall:        {rec:.3f}")
    print(f"F1:            {f1:.3f}")
    print(f"Saved pipeline: {out_path}")


if __name__ == '__main__':
    main()
