"""
Evaluation helpers: classification metrics, a self-check of those metrics and
all result charts.

`Exited = 1` (the customer left) is always the positive class.
"""

import math

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

METRIC_NAMES = ["accuracy", "precision", "recall", "f1", "roc_auc"]
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
}


def finish_figure(fig, save_path, show=False):
    """Save a figure as PNG; show it (notebook) or close it (script)."""
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def get_positive_class_scores(model, X):
    """Return a score per row: the higher, the more likely the customer churns.

    Models with `predict_proba` give the probability of class 1. The SVM is
    built without probabilities, so its `decision_function` (signed distance
    from the separating boundary) is used. ROC-AUC only needs the ranking of
    the scores, so both kinds of score work.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def compute_classification_metrics(y_true, y_pred, y_score=None):
    """Compute all reported metrics for the positive class (Exited = 1)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)) if y_score is not None else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_samples": int(len(y_true)),
    }


def verify_metrics_against_confusion_matrix(metrics):
    """Recalculate Accuracy, Precision, Recall and F1 by hand from TP/FP/TN/FN.

    This proves that the reported numbers really come from the predictions.
    Raises AssertionError if anything disagrees with scikit-learn's values.
    """
    tp, tn, fp, fn = metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"]
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    manual = {
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0,
    }

    problems = []
    if total != metrics["n_samples"]:
        problems.append(f"confusion matrix total {total} != number of samples {metrics['n_samples']}")
    for name, value in manual.items():
        if not math.isclose(metrics[name], value, abs_tol=1e-9):
            problems.append(f"{name}: reported {metrics[name]:.6f}, recalculated {value:.6f}")
    if problems:
        raise AssertionError("Metric verification failed: " + "; ".join(problems))
    return manual


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, model_name, save_path, show=False):
    """Confusion matrix: rows = true class, columns = predicted class."""
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["Stayed (0)", "Exited (1)"],
        cmap="Blues",
        colorbar=False,
        values_format="d",
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}\n(untouched test set)")
    finish_figure(fig, save_path, show)
    return fig


def plot_roc_curve(y_true, y_score, model_name, save_path, show=False):
    """ROC curve of one model with its AUC in the legend."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_value = roc_auc_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5.8, 5))
    ax.plot(fpr, tpr, linewidth=2.2, color="#1f6feb", label=f"{model_name} (AUC = {auc_value:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random guessing (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR = Recall)")
    ax.set_title("ROC Curve on the test set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    finish_figure(fig, save_path, show)
    return fig


def _cv_metric_table(summary_df, suffix):
    table = summary_df.set_index("model")[[f"{metric}_{suffix}" for metric in METRIC_NAMES]]
    table.columns = [METRIC_LABELS[metric] for metric in METRIC_NAMES]
    return table


def plot_cv_comparison(summary_df, save_path, show=False):
    """Grouped bar chart of mean CV scores (error bars = standard deviation)."""
    means = _cv_metric_table(summary_df, "mean")
    stds = _cv_metric_table(summary_df, "std")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    means.plot(kind="bar", yerr=stds, ax=ax, capsize=3, width=0.8, colormap="viridis")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean score over 5 folds")
    ax.set_xlabel("")
    ax.set_title("Model comparison - Stratified 5-Fold Cross-Validation (training data only)")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="y", alpha=0.3)
    finish_figure(fig, save_path, show)
    return fig


def plot_cv_heatmap(summary_df, save_path, show=False):
    """Heatmap table of the mean CV scores - easy to read on a slide."""
    means = _cv_metric_table(summary_df, "mean")
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(means) + 1.6))
    sns.heatmap(means, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1, cbar=False, ax=ax)
    ax.set_title("Mean cross-validation scores (5 folds)")
    ax.set_ylabel("")
    finish_figure(fig, save_path, show)
    return fig


def plot_train_vs_validation(summary_df, save_path, metric="f1", show=False):
    """Compare training-fold and validation-fold scores to spot overfitting."""
    table = summary_df.set_index("model")[[f"train_{metric}_mean", f"{metric}_mean"]]
    table.columns = [f"Training folds {METRIC_LABELS[metric]}", f"Validation folds {METRIC_LABELS[metric]}"]
    fig, ax = plt.subplots(figsize=(10, 5))
    table.plot(kind="bar", ax=ax, width=0.75, color=["#9ecae1", "#08519c"])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_title(f"Training vs validation {METRIC_LABELS[metric]} - a large gap suggests overfitting")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    finish_figure(fig, save_path, show)
    return fig


def plot_tree_depth_curve(depth_df, save_path, show=False):
    """Underfitting vs overfitting: Decision Tree F1 as the tree gets deeper."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(depth_df["max_depth"], depth_df["train_f1_mean"], marker="o", label="Training folds")
    ax.plot(depth_df["max_depth"], depth_df["validation_f1_mean"], marker="o", label="Validation folds")
    best_row = depth_df.loc[depth_df["validation_f1_mean"].idxmax()]
    ax.axvline(best_row["max_depth"], color="grey", linestyle="--", alpha=0.7,
               label=f"Best validation depth = {int(best_row['max_depth'])}")
    ax.set_xticks(depth_df["max_depth"])
    ax.set_xlabel("max_depth of the Decision Tree")
    ax.set_ylabel("Mean F1-score (5-fold CV)")
    ax.set_title("Underfitting (left) vs overfitting (right)")
    ax.legend()
    ax.grid(alpha=0.3)
    finish_figure(fig, save_path, show)
    return fig


def plot_permutation_importance(importance_df, model_name, save_path, show=False):
    """Horizontal bar chart: how much F1 drops when a feature is shuffled."""
    data = importance_df.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(data) + 1.5))
    ax.barh(data["feature"], data["importance_mean"], xerr=data["importance_std"], color="#2b8cbe", capsize=3)
    ax.set_xlabel("Mean drop in F1-score when the feature is shuffled")
    ax.set_title(f"Permutation feature importance - {model_name}")
    ax.grid(axis="x", alpha=0.3)
    finish_figure(fig, save_path, show)
    return fig


def format_metric(value):
    """Format a metric for tables; missing values become 'n/a'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.3f}"


def cv_summary_markdown(summary_df):
    """Return the CV summary as a Markdown table (mean +/- std)."""
    header = "| Model | " + " | ".join(METRIC_LABELS[m] for m in METRIC_NAMES) + " |"
    divider = "|---|" + "---|" * len(METRIC_NAMES)
    lines = [header, divider]
    for _, row in summary_df.iterrows():
        cells = [f"{row[f'{m}_mean']:.3f} ± {row[f'{m}_std']:.3f}" for m in METRIC_NAMES]
        name = row["model"] + (" *(additional)*" if row.get("additional_model", False) else "")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cv_summary_rounded(summary_df):
    """A compact, rounded copy of the CV summary for display in the notebook."""
    columns = ["model"] + [f"{m}_mean" for m in METRIC_NAMES] + [f"{m}_std" for m in METRIC_NAMES]
    return pd.DataFrame(summary_df[columns]).round(3)
