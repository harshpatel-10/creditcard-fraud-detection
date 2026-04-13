"""
threshold_optimizer.py
----------------------
Business cost–driven classification threshold selection.
Instead of using the default 0.5 cutoff, find the threshold that
minimizes total expected cost (missed fraud vs. false alarms).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, f1_score
from typing import Literal, Tuple
import logging

logger = logging.getLogger(__name__)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    strategy: Literal["f1", "cost", "recall_target"] = "f1",
    # Cost-based parameters (strategy="cost")
    cost_fn: float = 150.0,    # avg cost of missing a fraud ($)
    cost_fp: float = 5.0,      # cost of a false alert ($)
    # Recall target (strategy="recall_target")
    min_recall: float = 0.95,
) -> float:
    """
    Find the optimal probability threshold under different business objectives.

    Parameters
    ----------
    y_true    : True binary labels (0/1)
    y_proba   : Predicted fraud probabilities
    strategy  :
        "f1"            → maximize F1 score
        "cost"          → minimize total expected cost
        "recall_target" → highest precision at min_recall constraint
    cost_fn   : Expected dollar cost of a missed fraud (false negative)
    cost_fp   : Expected dollar cost of a false alarm (false positive)
    min_recall: Minimum acceptable recall (for strategy="recall_target")

    Returns
    -------
    float : Optimal threshold
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)

    if strategy == "f1":
        f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-9)
        best_idx = np.argmax(f1_scores[:-1])
        threshold = thresholds[best_idx]
        logger.info(f"Threshold (F1-optimal): {threshold:.4f} | "
                    f"P={precisions[best_idx]:.3f}  R={recalls[best_idx]:.3f}  "
                    f"F1={f1_scores[best_idx]:.3f}")

    elif strategy == "cost":
        n = len(y_true)
        n_pos = y_true.sum()
        n_neg = n - n_pos

        costs = []
        for i, thresh in enumerate(thresholds):
            pred = (y_proba >= thresh).astype(int)
            fn = ((pred == 0) & (y_true == 1)).sum()  # missed fraud
            fp = ((pred == 1) & (y_true == 0)).sum()  # false alarm
            total_cost = fn * cost_fn + fp * cost_fp
            costs.append(total_cost)

        best_idx = np.argmin(costs)
        threshold = thresholds[best_idx]
        logger.info(f"Threshold (cost-optimal): {threshold:.4f} | "
                    f"P={precisions[best_idx]:.3f}  R={recalls[best_idx]:.3f}  "
                    f"Min cost=${costs[best_idx]:,.0f}")

    elif strategy == "recall_target":
        # Among all thresholds achieving >= min_recall, pick highest precision
        valid_mask = recalls[:-1] >= min_recall
        if not valid_mask.any():
            logger.warning(f"No threshold achieves recall >= {min_recall}. "
                           "Returning threshold for max recall.")
            threshold = thresholds[0]
        else:
            best_idx = np.argmax(precisions[:-1][valid_mask])
            threshold = thresholds[:-1][valid_mask][best_idx]
            logger.info(f"Threshold (recall≥{min_recall}): {threshold:.4f} | "
                        f"P={precisions[:-1][valid_mask][best_idx]:.3f}  "
                        f"R={recalls[:-1][valid_mask][best_idx]:.3f}")
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return float(threshold)


def cost_curve_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_fn: float = 150.0,
    cost_fp: float = 5.0,
    save_path: str = None,
) -> pd.DataFrame:
    """
    Compute total cost at every threshold and return as a DataFrame.
    Optionally save a matplotlib figure.
    """
    _, _, thresholds = precision_recall_curve(y_true, y_proba)

    rows = []
    for thresh in thresholds:
        pred = (y_proba >= thresh).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()
        tn = ((pred == 0) & (y_true == 0)).sum()
        rows.append({
            "threshold":  thresh,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision":  tp / (tp + fp + 1e-9),
            "recall":     tp / (tp + fn + 1e-9),
            "cost_fn_total": fn * cost_fn,
            "cost_fp_total": fp * cost_fp,
            "total_cost":    fn * cost_fn + fp * cost_fp,
        })

    df = pd.DataFrame(rows)

    if save_path:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(df["threshold"], df["total_cost"],     label="Total Cost",    color="#e63946", lw=2)
        ax.plot(df["threshold"], df["cost_fn_total"],  label="Fraud Miss Cost", color="#f4a261", lw=1.5, ls="--")
        ax.plot(df["threshold"], df["cost_fp_total"],  label="False Alert Cost", color="#457b9d", lw=1.5, ls="--")
        opt_row = df.loc[df["total_cost"].idxmin()]
        ax.axvline(opt_row["threshold"], color="green", ls=":", label=f"Optimal={opt_row['threshold']:.2f}")
        ax.set_xlabel("Classification Threshold")
        ax.set_ylabel("Expected Cost ($)")
        ax.set_title("Business Cost vs. Classification Threshold")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"Cost curve saved to {save_path}")

    return df
