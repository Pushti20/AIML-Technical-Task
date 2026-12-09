from __future__ import annotations
import json, time, warnings
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figures'
OUT = ROOT / 'outputs'
FIG.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def build_models():
    return {
        'Dummy Classifier': Pipeline([('model', DummyClassifier(strategy='most_frequent'))]),
        'KNN': Pipeline([('scaler', StandardScaler()), ('model', KNeighborsClassifier(n_neighbors=5))]),
        'Logistic Regression': Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression(max_iter=3000, solver='lbfgs', random_state=RANDOM_STATE))]),
    }


def save_eda(X_images, y):

    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for digit, ax in enumerate(axes.ravel()):
        idx = int(np.where(y == digit)[0][0])
        ax.imshow(X_images[idx], cmap='gray_r', vmin=0, vmax=16)
        ax.set_title(f'Digit {digit}'); ax.axis('off')
    fig.suptitle('Sample handwritten digits (8×8)'); fig.tight_layout()
    fig.savefig(FIG / 'sample_digits.png', dpi=160, bbox_inches='tight'); plt.close(fig)

    counts = pd.Series(y).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4)); counts.plot(kind='bar', ax=ax)
    ax.set(title='Class frequency', xlabel='Digit', ylabel='Number of images'); ax.set_xticklabels(counts.index, rotation=0)
    fig.tight_layout(); fig.savefig(FIG / 'class_distribution.png', dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4)); ax.hist(X_images.ravel(), bins=np.arange(-0.5, 17.5, 1), edgecolor='black')
    ax.set(title='Pixel intensity distribution', xlabel='Pixel value', ylabel='Count')
    fig.tight_layout(); fig.savefig(FIG / 'pixel_distribution.png', dpi=160); plt.close(fig)


    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for digit, ax in enumerate(axes.ravel()):
        ax.imshow(X_images[y == digit].mean(axis=0), cmap='gray_r', vmin=0, vmax=16)
        ax.set_title(f'Mean {digit}'); ax.axis('off')
    fig.suptitle('Mean pixel intensity by digit'); fig.tight_layout()
    fig.savefig(FIG / 'mean_digit_images.png', dpi=160, bbox_inches='tight'); plt.close(fig)


def main():
    warnings.filterwarnings('ignore', category=FutureWarning)
    data = load_digits()
    X_images, X, y = data.images, data.data, data.target
    assert X.shape == (1797, 64) and X_images.shape == (1797, 8, 8)
    assert int(X.min()) == 0 and int(X.max()) == 16
    save_eda(X_images, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {'accuracy': 'accuracy', 'macro_f1': 'f1_macro'}
    rows, fitted = [], {}
    for name, pipeline in build_models().items():
        start = time.perf_counter()
        cv_result = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring,
                                  return_train_score=False, n_jobs=-1)
        cv_elapsed = time.perf_counter() - start
        fit_start = time.perf_counter(); pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - fit_start
        pred = pipeline.predict(X_test)
        rows.append({
            'model': name,
            'cv_accuracy_mean': float(np.mean(cv_result['test_accuracy'])),
            'cv_accuracy_std': float(np.std(cv_result['test_accuracy'], ddof=1)),
            'cv_macro_f1_mean': float(np.mean(cv_result['test_macro_f1'])),
            'cv_total_seconds': float(cv_elapsed),
            'final_fit_seconds': float(fit_seconds),
            'test_accuracy': float(accuracy_score(y_test, pred)),
            'test_macro_precision': float(precision_score(y_test, pred, average='macro', zero_division=0)),
            'test_macro_recall': float(recall_score(y_test, pred, average='macro', zero_division=0)),
            'test_macro_f1': float(f1_score(y_test, pred, average='macro', zero_division=0)),
        })
        fitted[name] = pipeline

    metrics = pd.DataFrame(rows).sort_values('cv_accuracy_mean', ascending=False)
    metrics.to_csv(ROOT / 'model_metrics.csv', index=False)

    best_name = str(metrics.iloc[0]['model'])
    best_model = fitted[best_name]
    joblib.dump(best_model, ROOT / 'model.joblib')
    test_pred = best_model.predict(X_test)

    cm = confusion_matrix(y_test, test_pred, labels=np.arange(10))
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10), ax=ax)
    ax.set(title=f'Confusion matrix – {best_name}', xlabel='Predicted digit', ylabel='Actual digit')
    fig.tight_layout(); fig.savefig(FIG / 'confusion_matrix.png', dpi=170); plt.close(fig)

    wrong = np.flatnonzero(test_pred != y_test)
    n_show = min(10, len(wrong))
    fig, axes = plt.subplots(2, 5, figsize=(10, 5))
    for ax in axes.ravel(): ax.axis('off')
    for ax, idx in zip(axes.ravel(), wrong[:n_show]):
        ax.imshow(X_test[idx].reshape(8, 8), cmap='gray_r', vmin=0, vmax=16)
        ax.set_title(f'Actual: {y_test[idx]} | Pred: {test_pred[idx]}', fontsize=9); ax.axis('off')
    fig.suptitle(f'Misclassified test images (showing {n_show} of {len(wrong)})')
    fig.tight_layout(); fig.savefig(FIG / 'misclassified_digits.png', dpi=170, bbox_inches='tight'); plt.close(fig)

    report = classification_report(y_test, test_pred, labels=np.arange(10), output_dict=True, zero_division=0)
    with open(OUT / 'classification_report.json', 'w') as f: json.dump(report, f, indent=2)

    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = []
    for flat in np.argsort(off.ravel())[::-1][:5]:
        actual, predicted = np.unravel_index(flat, off.shape)
        if off[actual, predicted] > 0:
            pairs.append({'actual': int(actual), 'predicted': int(predicted), 'count': int(off[actual, predicted])})
    summary = {
        'dataset': {'samples': int(len(y)), 'features': int(X.shape[1]), 'image_shape': [8, 8],
                    'classes': [int(v) for v in np.unique(y)], 'pixel_min': int(X.min()), 'pixel_max': int(X.max())},
        'split': {'train_samples': int(len(y_train)), 'test_samples': int(len(y_test)), 'test_size': 0.20,
                  'stratified': True, 'random_state': RANDOM_STATE},
        'cv': {'folds': 5, 'shuffle': True, 'random_state': RANDOM_STATE},
        'selected_model': best_name,
        'test_metrics': {'accuracy': float(accuracy_score(y_test, test_pred)),
                         'macro_precision': float(precision_score(y_test, test_pred, average='macro', zero_division=0)),
                         'macro_recall': float(recall_score(y_test, test_pred, average='macro', zero_division=0)),
                         'macro_f1': float(f1_score(y_test, test_pred, average='macro', zero_division=0))},
        'top_confusions': pairs,
        'misclassified_test_images': int(len(wrong)),
    }
    with open(OUT / 'training_summary.json', 'w') as f: json.dump(summary, f, indent=2)

    with open(ROOT / 'example_input.json', 'w') as f:
        json.dump({'pixels': X_test[0].reshape(8, 8).astype(int).tolist(), 'note': 'Example 8x8 matrix from the held-out test split.'}, f, indent=2)
    with open(OUT / 'test_set_predictions.csv', 'w') as f:
        pd.DataFrame({'actual': y_test, 'predicted': test_pred, 'correct': y_test == test_pred}).to_csv(f, index=False)

    print('Training completed.')
    print(f"Selected model (5-fold CV accuracy): {best_name}")
    print(metrics.to_string(index=False))
    print('Final held-out test metrics:', json.dumps(summary['test_metrics'], indent=2))
    print(f'Misclassified test samples: {len(wrong)}')
    print('Saved model.joblib, model_metrics.csv, figures/, outputs/, example_input.json')

if __name__ == '__main__': main()
