"""
models.py
---------
Model definitions, training, and cross-validation for credit card fraud detection.
Includes: Logistic Regression baseline, Random Forest, XGBoost, Isolation Forest (anomaly).
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import logging
from pathlib import Path
from typing import Dict, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
)
import xgboost as xgb

from preprocessing import FraudFeatureEngineer, build_resampling_pipeline, prepare_splits
from threshold_optimizer import find_optimal_threshold
from evaluate import plot_pr_curve, plot_roc_curve, plot_confusion_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


# ── Helpers ───────────────────────────────────────────────────────────────────
def eval_classifier(name: str, model, X_test, y_test, threshold: float = 0.5) -> Dict:
    """Evaluate a fitted classifier and return key metrics dict."""
    proba = model.predict_proba(X_test)[:, 1]
    pred  = (proba >= threshold).astype(int)

    metrics = {
        "name":       name,
        "threshold":  threshold,
        "precision":  precision_score(y_test, pred, zero_division=0),
        "recall":     recall_score(y_test, pred, zero_division=0),
        "f1":         f1_score(y_test, pred, zero_division=0),
        "roc_auc":    roc_auc_score(y_test, proba),
        "pr_auc":     average_precision_score(y_test, proba),
    }
    logger.info(
        f"{name:30s} → P={metrics['precision']:.3f}  R={metrics['recall']:.3f}  "
        f"F1={metrics['f1']:.3f}  ROC-AUC={metrics['roc_auc']:.4f}  "
        f"PR-AUC={metrics['pr_auc']:.4f}"
    )
    return metrics


# ── Model Definitions ─────────────────────────────────────────────────────────
def get_logistic_baseline():
    clf = LogisticRegression(
        class_weight="balanced", max_iter=1000,
        solver="lbfgs", C=0.1, random_state=42,
    )
    return build_resampling_pipeline(clf, strategy="none")


def get_random_forest():
    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    return build_resampling_pipeline(clf, strategy="smote", sampling_ratio=0.3)


def get_xgboost(scale_pos_weight: float = 1.0):
    clf = xgb.XGBClassifier(
        n_estimators=800,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,  # handles class imbalance
        eval_metric="aucpr",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
    )
    return build_resampling_pipeline(clf, strategy="none")


def get_isolation_forest():
    return IsolationForest(
        n_estimators=200,
        contamination=0.002,  # ~0.2% fraud rate
        random_state=42,
        n_jobs=-1,
    )


# ── Main Training ─────────────────────────────────────────────────────────────
def train(data_path: str = "data/raw/creditcard.csv"):
    logger.info("=" * 60)
    logger.info("Credit Card Fraud Detection — Training Pipeline")
    logger.info("=" * 60)

    # 1. Load & split
    df = pd.read_csv(data_path)
    logger.info(f"Dataset: {len(df):,} transactions | Fraud: {df['Class'].sum()} "
                f"({df['Class'].mean()*100:.3f}%)")

    X_train_raw, X_test_raw, y_train, y_test = prepare_splits(df)

    # 2. Feature engineering
    fe = FraudFeatureEngineer()
    X_train = fe.fit_transform(X_train_raw, y_train)
    X_test  = fe.transform(X_test_raw)

    # 3. Compute class imbalance ratio for XGBoost
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos
    logger.info(f"Class ratio: {neg}:{pos} → scale_pos_weight={scale_pos_weight:.1f}")

    # 4. Define models
    models = {
        "Logistic Regression (baseline)": get_logistic_baseline(),
        "Random Forest + SMOTE":          get_random_forest(),
        "XGBoost (cost-sensitive)":       get_xgboost(scale_pos_weight),
    }

    # 5. Train & evaluate
    results = {}
    fitted_models = {}

    for name, model in models.items():
        logger.info(f"\nTraining: {name} ...")
        model.fit(X_train, y_train)

        # Optimize classification threshold by business cost
        proba_train = model.predict_proba(X_train)[:, 1]
        opt_thresh  = find_optimal_threshold(y_train, proba_train, strategy="f1")

        metrics = eval_classifier(name, model, X_test, y_test, threshold=opt_thresh)
        results[name] = metrics
        fitted_models[name] = model

    # 6. Isolation Forest (anomaly approach — no predict_proba)
    iso = get_isolation_forest()
    iso.fit(X_train[y_train == 0])  # train only on legitimate transactions
    iso_scores = -iso.decision_function(X_test)  # higher = more anomalous
    iso_pred   = iso.predict(X_test)
    iso_pred   = np.where(iso_pred == -1, 1, 0)  # -1 means anomaly → fraud

    logger.info(
        f"{'Isolation Forest':30s} → P={precision_score(y_test, iso_pred):.3f}  "
        f"R={recall_score(y_test, iso_pred):.3f}  "
        f"F1={f1_score(y_test, iso_pred):.3f}  "
        f"ROC-AUC={roc_auc_score(y_test, iso_scores):.4f}"
    )

    # 7. Save best supervised model
    best_name = max(
        {k: v for k, v in results.items()},
        key=lambda k: results[k]["f1"]
    )
    best_model = fitted_models[best_name]
    joblib.dump(best_model, MODEL_DIR / "best_model.pkl")
    joblib.dump(fe,         MODEL_DIR / "feature_engineer.pkl")
    logger.info(f"\nBest model: {best_name} — saved to {MODEL_DIR}")

    # 8. Summary table
    summary = pd.DataFrame(results.values())
    summary = summary.set_index("name").round(4)
    print("\n── Results Summary ──────────────────────────────────")
    print(summary[["precision", "recall", "f1", "roc_auc", "pr_auc"]].to_string())

    return results, fitted_models


# ── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",     default="data/raw/creditcard.csv")
    parser.add_argument("--train",    action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    if args.train:
        train(args.data)
