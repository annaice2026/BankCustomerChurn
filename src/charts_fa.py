"""
Persian (Farsi) versions of the charts used in the Persian presentation.

Run from the project root AFTER `python src/eda.py` and `python src/train.py`:
    python src/charts_fa.py

(`python presentation/build_presentation_fa.py` also runs this automatically.)

Nothing is retrained: every chart is redrawn from the result files that
train.py and eda.py saved, so the numbers are identical to the English
charts. The output goes to results/figures_fa/ with the same file names as
the English charts in results/figures/.

matplotlib 3.11 shapes Persian text correctly (joined letters, right-to-left
order) with its bundled DejaVu Sans font, so no extra packages are needed.
Metric names (Accuracy, Precision, Recall, F1, ROC-AUC) stay in English, as in
the course slides and the presentation.
"""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import ConfusionMatrixDisplay

import config
from data_loader import load_dataset
from evaluate import finish_figure

FIGURES_FA_DIR = config.RESULTS_DIR / "figures_fa"

MODEL_NAMES_FA = {
    "Logistic Regression": "رگرسیون لجستیک",
    "Decision Tree": "درخت تصمیم",
    "KNN": "KNN",
    "SVM": "SVM",
    "Neural Network (MLP)": "شبکهٔ عصبی (MLP)",
}
COLUMN_NAMES_FA = {
    "Geography": "کشور",
    "Gender": "جنسیت",
    "NumOfProducts": "تعداد محصولات",
    "HasCrCard": "داشتن کارت اعتباری",
    "IsActiveMember": "عضو فعال",
}
CATEGORY_NAMES_FA = {
    "France": "فرانسه",
    "Germany": "آلمان",
    "Spain": "اسپانیا",
    "Female": "زن",
    "Male": "مرد",
}
METRICS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
           ("f1", "F1"), ("roc_auc", "ROC-AUC")]

_DIGITS = str.maketrans("0123456789.,%", "۰۱۲۳۴۵۶۷۸۹٫٬٪")


def fa(text):
    """Latin digits, decimal point, thousands separator and % -> Persian."""
    return str(text).translate(_DIGITS)


def persian_ticks(ax, axis="both"):
    """Show the tick numbers of an axis with Persian digits."""
    formatter = FuncFormatter(lambda value, _: fa(f"{value:g}"))
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(formatter)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(formatter)


def _load_json(name):
    with open(config.RESULTS_DIR / name, encoding="utf-8") as file:
        return json.load(file)


def _load_csv(name):
    with open(config.RESULTS_DIR / name, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_target_distribution_fa(dataset_summary, save_path):
    counts = dataset_summary["target"]["counts"]
    values = [counts["0"], counts["1"]]
    total = sum(values)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(["ماند (۰)", "رفت (۱)"], values, color=["#4c9be8", "#e8684c"])
    for bar, count in zip(bars, values):
        ax.annotate(fa(f"{count:,}\n({count / total:.1%})"),
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom", fontsize=11)
    ax.set_ylim(0, max(values) * 1.2)
    ax.set_ylabel("تعداد مشتریان")
    ax.set_title("توزیع متغیر هدف (Exited)")
    persian_ticks(ax, "y")
    finish_figure(fig, save_path)


def plot_churn_rate_by_category_fa(raw_df, save_path):
    target = config.TARGET_COLUMN
    columns = [c for c in COLUMN_NAMES_FA if c in raw_df.columns]
    overall_rate = raw_df[target].mean()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
    for ax, column in zip(axes.flat, columns):
        rates = raw_df.groupby(column)[target].mean().sort_index() * 100
        if column in ("HasCrCard", "IsActiveMember"):
            labels = ["خیر (۰)" if value == 0 else "بله (۱)" for value in rates.index]
        else:
            labels = [fa(CATEGORY_NAMES_FA.get(str(value), value)) for value in rates.index]
        bars = ax.bar(labels, rates.values, color="#2b8cbe")
        for bar, value in zip(bars, rates.values):
            ax.annotate(fa(f"{value:.1f}%"), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9)
        ax.axhline(overall_rate * 100, color="#e8684c", linestyle="--", label=fa(f"میانگین کل {overall_rate:.1%}"))
        ax.set_title(f"نرخ ریزش بر اساس {COLUMN_NAMES_FA[column]}")
        ax.set_ylabel("نرخ ریزش (٪)")
        ax.set_ylim(0, max(rates.max() * 1.25, 5))
        ax.legend(fontsize=8)
        persian_ticks(ax, "y")
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    finish_figure(fig, save_path)


def plot_confusion_matrix_fa(test_metrics, save_path):
    m = test_metrics
    matrix = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    model_name = MODEL_NAMES_FA.get(m["model"], m["model"])
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    display = ConfusionMatrixDisplay(confusion_matrix=np.array(matrix),
                                     display_labels=["ماند (۰)", "رفت (۱)"])
    display.plot(cmap="Blues", colorbar=False, values_format="d", ax=ax)
    for text in display.text_.ravel():
        text.set_text(fa(text.get_text()))
    ax.set_xlabel("برچسب پیش‌بینی‌شده")
    ax.set_ylabel("برچسب واقعی")
    ax.set_title(f"ماتریس درهم‌ریختگی - {model_name}\n(دادهٔ آزمونِ دست‌نخورده)")
    finish_figure(fig, save_path)


def plot_cv_comparison_fa(cv_rows, save_path):
    models = [MODEL_NAMES_FA.get(row["model"], row["model"]) for row in cv_rows]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.16
    colors = plt.get_cmap("viridis")([i / (len(METRICS) - 1) for i in range(len(METRICS))])
    for index, ((key, label), color) in enumerate(zip(METRICS, colors)):
        positions = [i + (index - 2) * width for i in range(len(models))]
        ax.bar(positions, [float(row[f"{key}_mean"]) for row in cv_rows], width,
               yerr=[float(row[f"{key}_std"]) for row in cv_rows], capsize=3, color=color, label=label)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("میانگین امتیاز در ۵ بخش")
    ax.set_title("مقایسهٔ مدل‌ها - اعتبارسنجی متقابل لایه‌ای ۵ بخشی (فقط دادهٔ آموزش)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="y", alpha=0.3)
    persian_ticks(ax, "y")
    finish_figure(fig, save_path)


def plot_tree_depth_curve_fa(depth_rows, save_path):
    depths = [int(row["max_depth"]) for row in depth_rows]
    train = [float(row["train_f1_mean"]) for row in depth_rows]
    validation = [float(row["validation_f1_mean"]) for row in depth_rows]
    best_depth = depths[validation.index(max(validation))]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(depths, train, marker="o", label="بخش‌های آموزش")
    ax.plot(depths, validation, marker="o", label="بخش‌های اعتبارسنجی")
    ax.axvline(best_depth, color="grey", linestyle="--", alpha=0.7, label=f"بهترین عمق اعتبارسنجی = {fa(best_depth)}")
    ax.set_xticks(depths)
    ax.set_xlabel("حداکثر عمق درخت تصمیم (max_depth)")
    ax.set_ylabel("میانگین F1 (اعتبارسنجی متقابل ۵ بخشی)")
    ax.set_title("کم‌برازش (چپ) در برابر بیش‌برازش (راست)")
    ax.legend()
    ax.grid(alpha=0.3)
    persian_ticks(ax)
    finish_figure(fig, save_path)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    FIGURES_FA_DIR.mkdir(parents=True, exist_ok=True)

    plot_target_distribution_fa(_load_json("dataset_summary.json"), FIGURES_FA_DIR / "eda_target_distribution.png")
    plot_churn_rate_by_category_fa(load_dataset(), FIGURES_FA_DIR / "eda_churn_rate_by_category.png")
    plot_confusion_matrix_fa(_load_json("test_metrics.json"), FIGURES_FA_DIR / "test_confusion_matrix.png")
    plot_cv_comparison_fa(_load_csv("cv_results.csv"), FIGURES_FA_DIR / "cv_model_comparison.png")
    plot_tree_depth_curve_fa(_load_csv("decision_tree_depth_curve.csv"), FIGURES_FA_DIR / "decision_tree_depth_curve.png")
    print(f"Saved Persian charts to {FIGURES_FA_DIR.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
