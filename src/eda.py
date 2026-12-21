"""
Exploratory Data Analysis (EDA).

Run from the project root:
    python src/eda.py

It prints an overview of the dataset and saves tables and charts to
results/ and results/figures/. Nothing here changes the data; cleaning
decisions are made in preprocessing.py.
"""

import json
import math

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from pandas.api.types import is_numeric_dtype

import config
from data_loader import DatasetNotFoundError, compare_with_expected_schema, load_dataset
from evaluate import finish_figure

TARGET = config.TARGET_COLUMN


def _feature_frame(df):
    """The data without identifier columns (they are not useful for plots)."""
    return df.drop(columns=[c for c in config.ID_COLUMNS if c in df.columns])


def _continuous_columns(df):
    """Numerical feature columns with more than 5 distinct values."""
    return [
        column for column in df.columns
        if column != TARGET and is_numeric_dtype(df[column]) and df[column].nunique() > 5
    ]


def _low_cardinality_columns(df):
    """Categorical columns and numerical columns with at most 5 distinct values."""
    return [
        column for column in df.columns
        if column != TARGET and (not is_numeric_dtype(df[column]) or df[column].nunique() <= 5)
    ]


# ---------------------------------------------------------------------------
# Tables / checks
# ---------------------------------------------------------------------------
def dataset_overview(df):
    """Shape, column types, missing values and duplicates of the raw data."""
    missing = df.isna().sum()
    overview = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing_values_per_column": {c: int(v) for c, v in missing.items() if v > 0},
        "total_missing_values": int(missing.sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    if "CustomerId" in df.columns:
        overview["duplicate_customer_ids"] = int(df["CustomerId"].duplicated().sum())
    return overview


def target_distribution(df):
    """How many customers stayed (0) and how many left (1)."""
    counts = df[TARGET].value_counts().sort_index()
    return {
        "counts": {str(int(label)): int(count) for label, count in counts.items()},
        "churn_rate": float(df[TARGET].mean()),
    }


def find_suspicious_values(df):
    """Look for values that are impossible or unusual for each known column.

    Returns a list of human-readable findings. An empty finding list for a
    check means that check passed. Nothing is removed automatically.
    """
    findings = []

    def check(column, mask, description):
        if column in df.columns:
            count = int(mask(df[column]).sum())
            status = "OK" if count == 0 else "CHECK"
            findings.append(f"[{status}] {column}: {count} rows {description}")

    check("CreditScore", lambda s: (s < 300) | (s > 900), "outside the usual 300-900 credit-score range")
    check("Age", lambda s: (s < 18) | (s > 100), "with age below 18 or above 100")
    check("Tenure", lambda s: s < 0, "with negative tenure")
    check("Balance", lambda s: s < 0, "with a negative balance")
    check("EstimatedSalary", lambda s: s <= 0, "with a salary of zero or less")
    check("NumOfProducts", lambda s: s < 1, "with fewer than 1 product")
    for binary_column in ["HasCrCard", "IsActiveMember", TARGET]:
        check(binary_column, lambda s: ~s.isin([0, 1]) & s.notna(), "with a value other than 0 or 1")

    if "Balance" in df.columns:
        zero_share = float((df["Balance"] == 0).mean())
        findings.append(
            f"[INFO] Balance: {zero_share:.1%} of customers have a balance of exactly 0. "
            "This is plausible (e.g. customers who only use a credit card), so the rows are kept."
        )

    # A feature that is almost identical to the target could be "leaking" the
    # answer (for example a column filled in *after* the customer left).
    features = _feature_frame(df)
    for column in features.columns:
        if column != TARGET and is_numeric_dtype(features[column]) and features[column].nunique() > 1:
            correlation = features[column].corr(features[TARGET])
            if not math.isnan(correlation) and abs(correlation) > 0.8:
                findings.append(
                    f"[CHECK] {column}: correlation with {TARGET} is {correlation:.2f} - "
                    "possible target leakage, investigate before using it."
                )
    return findings


def outlier_summary(df):
    """Count values outside 1.5 x IQR for every continuous column.

    These are *potential* outliers. In this dataset they are real customers
    (e.g. older customers), so they are reported but not removed.
    """
    rows = []
    for column in _continuous_columns(_feature_frame(df)):
        q1, q3 = df[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((df[column] < lower) | (df[column] > upper)).sum())
        rows.append({
            "column": column,
            "min": float(df[column].min()),
            "max": float(df[column].max()),
            "lower_fence": float(lower),
            "upper_fence": float(upper),
            "potential_outliers": count,
            "share": count / len(df),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_target_distribution(df, save_path, show=False):
    counts = df[TARGET].value_counts().sort_index()
    labels = ["Stayed (0)" if label == 0 else "Exited (1)" for label in counts.index]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(labels, counts.values, color=["#4c9be8", "#e8684c"])
    for bar, count in zip(bars, counts.values):
        ax.annotate(f"{count}\n({count / counts.sum():.1%})", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_ylabel("Number of customers")
    ax.set_title(f"Target distribution: {TARGET}")
    finish_figure(fig, save_path, show)
    return fig


def plot_numeric_distributions(df, save_path, show=False):
    """Histogram of every continuous feature, split by churn status."""
    columns = _continuous_columns(_feature_frame(df))
    n_cols = 3
    n_rows = math.ceil(len(columns) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows), squeeze=False)
    plot_df = df.assign(Churn=df[TARGET].map({0: "Stayed", 1: "Exited"}))
    for ax, column in zip(axes.flat, columns):
        # Few distinct values (e.g. Tenure) -> one bar per value; otherwise 30 bins.
        bin_settings = {"discrete": True} if plot_df[column].nunique() <= 15 else {"bins": 30}
        sns.histplot(data=plot_df, x=column, hue="Churn", hue_order=["Stayed", "Exited"],
                     multiple="stack", palette={"Stayed": "#4c9be8", "Exited": "#e8684c"},
                     ax=ax, **bin_settings)
        ax.set_title(column)
        if plot_df[column].abs().max() >= 10_000:
            # Show large amounts as e.g. "150k" so the axis labels do not overlap.
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
        legend = ax.get_legend()
        if legend is not None and ax is not axes.flat[0]:
            legend.remove()  # one legend (on the first chart) is enough
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    fig.suptitle("Feature distributions by churn status", fontsize=14)
    finish_figure(fig, save_path, show)
    return fig


def plot_churn_rate_by_category(df, save_path, show=False):
    """Share of customers who left, per category of each low-cardinality feature."""
    columns = _low_cardinality_columns(_feature_frame(df))
    overall_rate = df[TARGET].mean()
    n_cols = 3
    n_rows = math.ceil(len(columns) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows), squeeze=False)
    for ax, column in zip(axes.flat, columns):
        rates = df.groupby(column)[TARGET].mean().sort_index() * 100
        bars = ax.bar(rates.index.astype(str), rates.values, color="#2b8cbe")
        for bar, value in zip(bars, rates.values):
            ax.annotate(f"{value:.1f}%", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9)
        ax.axhline(overall_rate * 100, color="#e8684c", linestyle="--", label=f"Overall {overall_rate:.1%}")
        ax.set_title(f"Churn rate by {column}")
        ax.set_ylabel("Churn rate (%)")
        ax.set_ylim(0, max(rates.max() * 1.25, 5))
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    finish_figure(fig, save_path, show)
    return fig


def plot_outlier_boxplots(df, save_path, show=False):
    columns = _continuous_columns(_feature_frame(df))
    fig, axes = plt.subplots(1, len(columns), figsize=(3 * len(columns), 4.5), squeeze=False)
    for ax, column in zip(axes.flat, columns):
        sns.boxplot(y=df[column], ax=ax, color="#9ecae1")
        ax.set_title(column)
        ax.set_ylabel("")
    fig.suptitle("Box plots - points beyond the whiskers are potential outliers", fontsize=13)
    finish_figure(fig, save_path, show)
    return fig


def plot_correlation_heatmap(df, save_path, show=False):
    features = _feature_frame(df)
    numeric = [c for c in features.columns if is_numeric_dtype(features[c])]
    corr = features[numeric].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation between numerical columns (including the target)")
    finish_figure(fig, save_path, show)
    return fig


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------
def run_eda(raw_df, show=False):
    """Compute all EDA tables, save all charts and return a summary dictionary."""
    config.ensure_output_dirs()
    figures = config.FIGURES_DIR

    summary = dataset_overview(raw_df)
    summary["schema_check"] = compare_with_expected_schema(raw_df)
    summary["target"] = target_distribution(raw_df)
    summary["suspicious_value_checks"] = find_suspicious_values(raw_df)

    outliers = outlier_summary(raw_df)
    outliers.to_csv(config.RESULTS_DIR / "outlier_summary.csv", index=False)
    summary["potential_outliers"] = {row["column"]: int(row["potential_outliers"]) for _, row in outliers.iterrows()}

    raw_df.describe(include="all").T.to_csv(config.RESULTS_DIR / "descriptive_statistics.csv")

    plot_target_distribution(raw_df, figures / "eda_target_distribution.png", show)
    plot_numeric_distributions(raw_df, figures / "eda_numeric_distributions.png", show)
    plot_churn_rate_by_category(raw_df, figures / "eda_churn_rate_by_category.png", show)
    plot_outlier_boxplots(raw_df, figures / "eda_outlier_boxplots.png", show)
    plot_correlation_heatmap(raw_df, figures / "eda_correlation_heatmap.png", show)

    with open(config.RESULTS_DIR / "dataset_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    return summary


def main():
    try:
        df = load_dataset()
    except DatasetNotFoundError as error:
        print(error)
        raise SystemExit(1)

    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 30)

    print("\n=== First 5 rows ===")
    print(df.head())
    print("\n=== Column data types ===")
    print(df.dtypes)
    print("\n=== Descriptive statistics ===")
    print(df.describe().T)

    summary = run_eda(df)

    schema = summary["schema_check"]
    print("\n=== Schema check against the commonly reported columns ===")
    print("Matches expected schema:", schema["matches_expected"])
    print("Missing columns:", schema["missing_columns"] or "none")
    print("Extra columns:", schema["extra_columns"] or "none")

    print("\n=== Missing values and duplicates ===")
    print("Total missing values:", summary["total_missing_values"], summary["missing_values_per_column"])
    print("Duplicate rows:", summary["duplicate_rows"])

    print("\n=== Target distribution ===")
    print(summary["target"])

    print("\n=== Suspicious value checks ===")
    for finding in summary["suspicious_value_checks"]:
        print(" ", finding)

    print("\n=== Potential outliers (1.5 x IQR rule, NOT removed) ===")
    print(summary["potential_outliers"])

    print(f"\nSaved tables to {config.RESULTS_DIR} and charts to {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
