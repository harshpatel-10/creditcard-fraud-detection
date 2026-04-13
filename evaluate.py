"""
evaluate.py
-----------
Evaluation utilities: confusion matrix, ROC/PR curves, SHAP plots.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    average_precision_score, confusion_matrix,
    ConfusionMatrixDisplay,
)
import shap
import logging

logger = logging.getLogger(__name__)


def plot_roc_curve(y_true, y_proba, model_name: str = "Model", save_path: str = None):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#e63946", lw=2, label=f"{model_name} (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1, label="Random")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#e63946")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Fraud Detection", fontsize=14)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_pr_curve(y_true, y_proba, model_name: str = "Model", save_path: str = None):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)
    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, color="#457b9d", lw=2,
            label=f"{model_name} (AP = {pr_auc:.4f})")
    ax.axhline(baseline, color="gray", ls="--", lw=1,
               label=f"Random ({baseline:.4f})")
    ax.fill_between(recall, precision, alpha=0.1, color="#457b9d")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve — Fraud Detection", fontsize=14)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_confusion_matrix(y_true, y_pred, save_path: str = None):
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Legitimate", "Fraud"]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.5, ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14)

    # Annotate FN in red (missed frauds = expensive)
    fn_val = cm[1, 0]
    ax.texts[2].set_color("red")
    ax.texts[2].set_fontweight("bold")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def shap_summary(model, X_sample, max_display: int = 20, save_path: str = None):
    """Generate SHAP beeswarm summary plot for fraud model."""
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        # For binary classifiers shap_values is a list [class0, class1]
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values

        plt.figure(figsize=(10, 8))
        shap.summary_plot(sv, X_sample, max_display=max_display, show=False)
        plt.title("SHAP Feature Importance — Fraud Signals", fontsize=14)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
    except Exception as e:
        logger.warning(f"SHAP plot failed: {e}")
