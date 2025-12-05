import os
import sys
import argparse
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

try:
    from .features import build_feature_pipeline
    from .utils import ensure_dirs, DATA_DIR, MODELS_DIR
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from src.features import build_feature_pipeline
    from src.utils import ensure_dirs, DATA_DIR, MODELS_DIR

SEED = 42


def train_models(X_text, y, save_dir=MODELS_DIR) -> Dict[str, Any]:
    ensure_dirs()
    vectorizer, scaler, transform_fn, fit_transform_fn = build_feature_pipeline()
    X_all = fit_transform_fn(X_text)

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y, test_size=0.15, random_state=SEED, stratify=y
    )

    results = {}

    # Logistic Regression
    lr = LogisticRegression(class_weight='balanced', solver='saga', max_iter=2000, random_state=SEED, n_jobs=-1)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    results['lr'] = {
        'model': lr,
        'report': classification_report(y_test, y_pred, output_dict=True),
        'confusion': confusion_matrix(y_test, y_pred).tolist(),
        'acc': accuracy_score(y_test, y_pred),
        'f1_macro': f1_score(y_test, y_pred, average='macro'),
    }

    # LinearSVC
    svm = LinearSVC(class_weight='balanced', random_state=SEED)
    svm.fit(X_train, y_train)
    y_pred = svm.predict(X_test)
    results['svm'] = {
        'model': svm,
        'report': classification_report(y_test, y_pred, output_dict=True),
        'confusion': confusion_matrix(y_test, y_pred).tolist(),
        'acc': accuracy_score(y_test, y_pred),
        'f1_macro': f1_score(y_test, y_pred, average='macro'),
    }

    # AdaBoost (Decision Stumps)
    stump = DecisionTreeClassifier(max_depth=1, random_state=SEED)
    ada = AdaBoostClassifier(estimator=stump, n_estimators=100, random_state=SEED)
    ada.fit(X_train, y_train)
    y_pred = ada.predict(X_test)
    results['adaboost'] = {
        'model': ada,
        'report': classification_report(y_test, y_pred, output_dict=True),
        'confusion': confusion_matrix(y_test, y_pred).tolist(),
        'acc': accuracy_score(y_test, y_pred),
        'f1_macro': f1_score(y_test, y_pred, average='macro'),
    }

    # Save vectorizer & scaler
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(vectorizer, os.path.join(save_dir, 'tfidf_vectorizer.joblib'))
    joblib.dump(scaler, os.path.join(save_dir, 'numeric_scaler.joblib'))

    # Save pipelines (here just model objects expecting combined features)
    joblib.dump(lr, os.path.join(save_dir, 'pipeline_lr.joblib'))
    joblib.dump(svm, os.path.join(save_dir, 'pipeline_svm.joblib'))
    joblib.dump(ada, os.path.join(save_dir, 'pipeline_adaboost.joblib'))

    # Pick best by macro F1
    best_key = max(results.keys(), key=lambda k: results[k]['f1_macro'])
    joblib.dump(results[best_key]['model'], os.path.join(save_dir, 'best_model.joblib'))
    print(f"Best model: {best_key} | F1(macro)={results[best_key]['f1_macro']:.3f}")
    return results


def _load_default_dataset():
    path = os.path.join(DATA_DIR, 'attitude_dataset_1000.csv')
    if not os.path.exists(path):
        raise FileNotFoundError("Dataset not found. Run data_prep.py --combine or upload via app.")
    df = pd.read_csv(path)
    return df['text'], df['label']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train models for attitude detection.')
    parser.add_argument('--quick-run', action='store_true', help='Train on a small subset for speed.')
    args = parser.parse_args()
    X_text, y = _load_default_dataset()
    if args.quick_run:
        X_text = X_text.sample(n=min(500, len(X_text)), random_state=SEED)
        y = y.loc[X_text.index]
    train_models(X_text, y)
