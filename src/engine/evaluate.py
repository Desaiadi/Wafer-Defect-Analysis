"""Metrics matching the paper: accuracy, macro-F1, per-class P/R/F1, confusion matrices.

Macro-F1 is the headline number (Tables 9-10) because accuracy is ~meaningless at 85%
'none'. Per-class F1 surfaces the paper's known weak spots (donut, scratch ~0.69).
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def collect_predictions(model, loader, device):
    """Run the model over a loader, returning (y_true, y_pred) as numpy arrays."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        ps.append(logits.argmax(1).cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def compute_metrics(y_true, y_pred, classes) -> dict:
    """Full metric bundle for one evaluation pass."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    n = len(classes)
    labels = list(range(n))
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    macro_p, macro_r, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "per_class": {
            classes[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(n)
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
    }


def plot_confusion_matrix(cm, classes, normalized=False, title="", save_path=None):
    """Render a confusion matrix heatmap (reproduces paper Figs. 6-7)."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalized else "d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
        cbar=True,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title or ("Normalized confusion matrix" if normalized else "Confusion matrix"))
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
