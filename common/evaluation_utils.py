"""
metrics_utils.py

Shared evaluation utilities used by all three required Website Module
experiments (Experiment 1: URL-only, Experiment 2: Screenshot-only,
Experiment 3: Fusion) and the ablation study. Centralizing this ensures
the three experiments are compared on identical metric computations and
identical plot styling, as the spec requires.
"""

import matplotlib

matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(y_true, y_pred, y_pred_proba) -> dict:
    """
    Compute the standard metric set required for every EMDTS model
    evaluation: accuracy, precision, recall, F1, ROC-AUC, and a full
    classification report.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_pred_proba)),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }


def plot_confusion_matrix(y_true, y_pred, class_names, title: str, out_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_curve(y_true, y_pred_proba, title: str, out_path: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_training_curves(history: dict, title: str, out_path: str) -> None:
    """Plot loss, accuracy, and AUC curves across training/validation."""
    metrics_to_plot = [
        ("loss", "val_loss", "Loss"),
        ("accuracy", "val_accuracy", "Accuracy"),
        ("auc", "val_auc", "AUC"),
    ]
    available = [m for m in metrics_to_plot if m[0] in history and m[1] in history]
    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4))
    if len(available) == 1:
        axes = [axes]

    for ax, (train_key, val_key, sub_title) in zip(axes, available):
        ax.plot(history[train_key], label="train")
        ax.plot(history[val_key], label="validation")
        ax.set_title(sub_title)
        ax.set_xlabel("Epoch")
        ax.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_comparison_bar_chart(results: dict, out_path: str) -> None:
    """
    Bar chart comparing accuracy/precision/recall/F1/ROC-AUC across
    multiple experiments (used for the required Experiment 1 vs 2 vs 3
    comparison and the ablation study configurations A/B/C).

    Args:
        results: dict mapping experiment/config name -> metrics dict
            (as returned by compute_classification_metrics).
        out_path: where to save the PNG.
    """
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    labels = list(results.keys())

    fig, ax = plt.subplots(figsize=(max(6, 2 * len(labels)), 5))
    x = range(len(metric_keys))
    width = 0.8 / max(len(labels), 1)

    for i, label in enumerate(labels):
        values = [results[label][m] for m in metric_keys]
        offsets = [xi + i * width for xi in x]
        ax.bar(offsets, values, width=width, label=label)

    ax.set_xticks([xi + (len(labels) - 1) * width / 2 for xi in x])
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Website Module — Experiment Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
