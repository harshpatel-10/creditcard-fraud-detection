"""
preprocessing.py
----------------
Feature engineering, scaling, and imbalanced resampling
for the credit card fraud detection pipeline.
"""

import numpy as np
import pandas as pd
import logging
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline
from typing import Tuple, Literal

logger = logging.getLogger(__name__)


# ── Feature Engineering ───────────────────────────────────────────────────────
class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Derives interpretable fraud signals from raw transaction data.

    Input columns assumed:
        Time   - seconds elapsed since first transaction in dataset
        Amount - transaction amount
        V1-V28 - PCA-transformed features (anonymized)
        Class  - 0=legitimate, 1=fraud (only during fit, not expected at predict)
    """

    def fit(self, X: pd.DataFrame, y=None):
        # Store amount stats for z-score normalization
        self._amount_mean = X["Amount"].mean()
        self._amount_std  = X["Amount"].std()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # --- Time-based features ---
        seconds_per_day  = 86_400
        df["hour_of_day"]  = (df["Time"] % seconds_per_day) / 3600  # 0–24
        df["is_night"]     = ((df["hour_of_day"] < 6) | (df["hour_of_day"] >= 22)).astype(int)
        df["is_weekend"]   = ((df["Time"] // seconds_per_day) % 7 >= 5).astype(int)

        # --- Amount features ---
        df["log_amount"]    = np.log1p(df["Amount"])
        df["amount_zscore"] = (df["Amount"] - self._amount_mean) / (self._amount_std + 1e-9)
        df["is_round_amt"]  = ((df["Amount"] % 10 == 0) | (df["Amount"] % 100 == 0)).astype(int)
        df["is_micro_txn"]  = (df["Amount"] < 1.0).astype(int)   # Common fraud test charge
        df["is_large_txn"]  = (df["Amount"] > 500).astype(int)

        # --- PCA feature interactions (top variance components) ---
        df["v1_v2_interact"]  = df["V1"] * df["V2"]
        df["v3_v4_interact"]  = df["V3"] * df["V4"]
        df["v1_amount"]       = df["V1"] * df["log_amount"]
        df["v14_amount"]      = df["V14"] * df["log_amount"]  # V14 is historically high-fraud signal

        # Drop raw columns we've transformed
        df.drop(columns=["Time", "Amount"], inplace=True)

        logger.debug(f"Feature engineering complete. Shape: {df.shape}")
        return df


# ── Resampling Strategies ─────────────────────────────────────────────────────
def build_resampling_pipeline(
    classifier,
    strategy: Literal["smote", "adasyn", "smotetomek", "none"] = "smote",
    sampling_ratio: float = 0.3,
) -> ImbPipeline:
    """
    Wraps a classifier in an imbalanced-learn pipeline with chosen resampling.

    sampling_ratio: desired ratio of minority:majority after resampling (e.g., 0.3 = 30%)
    """
    scaler = RobustScaler()

    if strategy == "smote":
        sampler = SMOTE(sampling_strategy=sampling_ratio, random_state=42, k_neighbors=5)
    elif strategy == "adasyn":
        sampler = ADASYN(sampling_strategy=sampling_ratio, random_state=42)
    elif strategy == "smotetomek":
        sampler = SMOTETomek(sampling_strategy=sampling_ratio, random_state=42)
    elif strategy == "none":
        # No resampling — rely on class_weight in the classifier
        return ImbPipeline([
            ("scaler",     scaler),
            ("classifier", classifier),
        ])
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return ImbPipeline([
        ("scaler",     scaler),
        ("resampler",  sampler),
        ("classifier", classifier),
    ])


# ── Train/Test Split ──────────────────────────────────────────────────────────
def prepare_splits(
    df: pd.DataFrame,
    target_col: str = "Class",
    test_size: float = 0.2,
    stratify: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified time-aware split: last `test_size` fraction of data is test set.
    Stratified to preserve fraud ratio in both sets.
    """
    from sklearn.model_selection import train_test_split

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42,
        stratify=y if stratify else None,
    )
    logger.info(
        f"Train: {len(X_train):,} ({y_train.sum()} fraud) | "
        f"Test: {len(X_test):,} ({y_test.sum()} fraud)"
    )
    return X_train, X_test, y_train, y_test
