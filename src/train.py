"""
Train, compare and evaluate the churn classifiers.

Run from the project root:
    python src/train.py                 # the full experiment (official results)
    python src/train.py --model svm     # look at ONE model on the test set
    python src/train.py --model all     # look at EVERY model on the test set

Model keys for --model: logistic, tree, knn, svm, mlp, all

Experimental design (full experiment, no --model)
-------------------------------------------------
1. Clean the data (remove duplicates and identifier columns).
2. Stratified 80/20 train-test split with a fixed random seed. The test set is
   then locked away until the very end.
3. Stratified 5-Fold Cross-Validation of every model on the training set.
   All models use exactly the same folds. Preprocessing lives inside each
   model's Pipeline, so it is re-fitted on the training folds every time and
   never sees the validation fold (no data leakage).
4. Pick the model with the best mean cross-validation F1-score (ROC-AUC breaks
   ties). The test set is NOT used for this choice.
5. Re-fit the chosen model on the whole training set and evaluate it ONCE on
   the untouched test set.
6. Save the metrics, charts and the trained model to results/.

Model comparison mode (--model)
-------------------------------
Uses exactly the same data, split, folds and preprocessing, but trains the
model(s) you name and shows their cross-validation AND test-set results.
Everything is saved under results/compare/, so the official results in
results/ (and the report and presentations built from them) do not change.
This mode is for learning. Choosing the final model by its test-set score
would make that score look better than it really is, so the official choice
is still made by cross-validation only.
"""

import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate, validation_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config
from data_loader import DatasetNotFoundError, load_dataset
from evaluate import (
    METRIC_LABELS,
    METRIC_NAMES,
    compute_classification_metrics,
    cv_summary_markdown,
    format_metric,
    get_positive_class_scores,
    plot_confusion_matrix,
    plot_cv_comparison,
    plot_cv_heatmap,
    plot_permutation_importance,
    plot_roc_curve,
    plot_train_vs_validation,
    plot_tree_depth_curve,
    verify_metrics_against_confusion_matrix,
)
from preprocessing import (
    build_preprocessor,
    describe_split,
    get_column_types,
    prepare_dataset,
    split_features_target,
    split_train_test,
)

NEURAL_NETWORK_NAME = "Neural Network (MLP)"
ADDITIONAL_MODELS = {NEURAL_NETWORK_NAME}

# Short keys for the --model option -> full model names.
MODEL_KEYS = {
    "logistic": "Logistic Regression",
    "tree": "Decision Tree",
    "knn": "KNN",
    "svm": "SVM",
    "mlp": NEURAL_NETWORK_NAME,
}
COMPARE_DIR = config.RESULTS_DIR / "compare"

# Short, beginner-friendly descriptions (also used by the presentation).
MODEL_DESCRIPTIONS = {
    "Logistic Regression": "Weighted sum of the features passed through a sigmoid curve to give a churn probability.",
    "Decision Tree": "A flow-chart of yes/no questions about the features, learned from the data (max_depth=5).",
    "KNN": "Looks at the 15 most similar customers and predicts the majority outcome among them.",
    "SVM": "Finds the boundary with the widest margin between churners and stayers (RBF kernel).",
    NEURAL_NETWORK_NAME: "Two hidden layers (32 and 16 neurons) of a multilayer perceptron (additional model).",
}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_model_pipelines(numeric_columns, categorical_columns):
    """Create one unfitted Pipeline (preprocessing + model) per algorithm.

    The second value of each pair says whether the numerical features are
    standardised. Distance- and weight-based models need scaling; a decision
    tree does not.
    """
    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE), True),
        "Decision Tree": (DecisionTreeClassifier(max_depth=5, random_state=config.RANDOM_STATE), False),
        "KNN": (KNeighborsClassifier(n_neighbors=15), True),
        "SVM": (SVC(kernel="rbf", C=1.0, gamma="scale", random_state=config.RANDOM_STATE), True),
    }
    if config.INCLUDE_NEURAL_NETWORK:
        models[NEURAL_NETWORK_NAME] = (
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                max_iter=500,
                early_stopping=True,
                random_state=config.RANDOM_STATE,
            ),
            True,
        )

    pipelines = {}
    for name, (estimator, scale_numeric) in models.items():
        pipelines[name] = Pipeline([
            ("preprocess", build_preprocessor(numeric_columns, categorical_columns, scale_numeric=scale_numeric)),
            ("model", estimator),
        ])
    return pipelines


def get_cv_splitter():
    """Stratified 5-fold splitter. A fixed seed gives identical folds for every model."""
    return StratifiedKFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)


def get_scoring():
    """Metrics computed on every validation fold (positive class = 1)."""
    return {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }


# ---------------------------------------------------------------------------
# Experiment steps
# ---------------------------------------------------------------------------
def run_cross_validation(pipelines, X_train, y_train, verbose=True):
    """Stratified 5-fold CV of every pipeline on the training data only.

    Returns (summary table with mean/std per metric, table with every fold).
    """
    cv = get_cv_splitter()
    summary_rows, fold_rows = [], []
    for name, pipeline in pipelines.items():
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            scores = cross_validate(
                pipeline, X_train, y_train, cv=cv, scoring=get_scoring(),
                return_train_score=True, error_score="raise",
            )
        elapsed = time.perf_counter() - start

        row = {"model": name, "additional_model": name in ADDITIONAL_MODELS}
        for metric in METRIC_NAMES:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
            row[f"train_{metric}_mean"] = float(np.mean(scores[f"train_{metric}"]))
        row["fit_time_seconds_mean"] = float(np.mean(scores["fit_time"]))
        summary_rows.append(row)

        for fold in range(config.N_SPLITS):
            fold_rows.append({
                "model": name,
                "fold": fold + 1,
                **{metric: float(scores[f"test_{metric}"][fold]) for metric in METRIC_NAMES},
            })

        if verbose:
            print(f"  {name:<22} F1 = {row['f1_mean']:.3f} ± {row['f1_std']:.3f}   "
                  f"ROC-AUC = {row['roc_auc_mean']:.3f}   ({elapsed:.1f}s)")
    return pd.DataFrame(summary_rows), pd.DataFrame(fold_rows)


def select_best_model(cv_summary):
    """Choose the final model from the cross-validation results only."""
    candidates = cv_summary
    if not config.ALLOW_ADDITIONAL_MODEL_SELECTION:
        candidates = cv_summary[~cv_summary["additional_model"]]
    ranked = candidates.sort_values(
        [f"{config.SELECTION_METRIC}_mean", f"{config.TIE_BREAK_METRIC}_mean"], ascending=False
    ).reset_index(drop=True)
    return ranked.loc[0, "model"], ranked


def run_tree_depth_experiment(numeric_columns, categorical_columns, X_train, y_train, depths=range(1, 21)):
    """Cross-validated F1 of a Decision Tree for increasing depths (training data only).

    Shallow trees underfit (both scores low); very deep trees overfit
    (training score keeps rising while the validation score falls).
    """
    depths = list(depths)
    pipeline = Pipeline([
        ("preprocess", build_preprocessor(numeric_columns, categorical_columns, scale_numeric=False)),
        ("model", DecisionTreeClassifier(random_state=config.RANDOM_STATE)),
    ])
    train_scores, validation_scores = validation_curve(
        pipeline, X_train, y_train, param_name="model__max_depth", param_range=depths,
        cv=get_cv_splitter(), scoring="f1",
    )
    return pd.DataFrame({
        "max_depth": depths,
        "train_f1_mean": train_scores.mean(axis=1),
        "validation_f1_mean": validation_scores.mean(axis=1),
    })


def fit_and_evaluate_on_test(pipeline, X_train, y_train, X_test, y_test):
    """Fit on the full training set, then predict the untouched test set once."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        model = clone(pipeline).fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_score = get_positive_class_scores(model, X_test)
    metrics = compute_classification_metrics(y_test, y_pred, y_score)
    return model, metrics, y_pred, y_score


def compute_permutation_importance(model, X_test, y_test):
    """How much the test F1 drops when one original feature is randomly shuffled.

    Used only to *interpret* the already-chosen model, never to choose it.
    """
    result = permutation_importance(
        model, X_test, y_test, scoring="f1", n_repeats=10, random_state=config.RANDOM_STATE
    )
    return pd.DataFrame({
        "feature": list(X_test.columns),
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def write_results_summary(path, cleaning_info, split_summary, cv_summary, best_name, test_metrics, importance_df):
    """Write a Markdown summary that can be pasted into the report."""
    m = test_metrics
    majority_accuracy = (m["tn"] + m["fp"]) / m["n_samples"]
    lines = [
        "# Experiment results (generated by src/train.py)",
        "",
        "## Data",
        f"- Rows after cleaning: {cleaning_info['rows_after_cleaning']} "
        f"(duplicates removed: {cleaning_info['duplicate_rows_removed']})",
        f"- Identifier columns removed: {', '.join(cleaning_info['identifier_columns_removed']) or 'none'}",
        f"- Training set: {split_summary['train_rows']} rows, churn rate {split_summary['train_churn_rate']:.2%}",
        f"- Test set: {split_summary['test_rows']} rows, churn rate {split_summary['test_churn_rate']:.2%}",
        "",
        f"## Stratified {config.N_SPLITS}-fold cross-validation (training set, mean ± std)",
        "",
        cv_summary_markdown(cv_summary),
        "",
        f"Selection rule: highest mean CV {METRIC_LABELS[config.SELECTION_METRIC]} "
        f"(ties broken by {METRIC_LABELS[config.TIE_BREAK_METRIC]})"
        + ("" if config.ALLOW_ADDITIONAL_MODEL_SELECTION else ", chosen among the four main algorithms")
        + ".",
        "",
        f"**Selected model: {best_name}**",
        "",
        "## Selected model on the untouched test set",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {METRIC_LABELS[name]} | {format_metric(m[name])} |" for name in METRIC_NAMES],
        "",
        "Confusion matrix (positive class = Exited = 1):",
        "",
        "| | Predicted Stayed (0) | Predicted Exited (1) |",
        "|---|---|---|",
        f"| **Actually Stayed (0)** | TN = {m['tn']} | FP = {m['fp']} |",
        f"| **Actually Exited (1)** | FN = {m['fn']} | TP = {m['tp']} |",
        "",
        f"For reference, always predicting 'Stayed' would reach an accuracy of {majority_accuracy:.3f} "
        "on this test set while finding zero churners.",
        "",
        "## Most important features (permutation importance on the test set, F1 drop)",
        "",
        *[f"{i + 1}. {row.feature}: {row.importance_mean:.3f} ± {row.importance_std:.3f}"
          for i, row in enumerate(importance_df.head(5).itertuples())],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def load_and_split():
    """Steps 1-2, shared by both modes: load, clean and split the data."""
    print("Step 1 - Load and clean the data")
    try:
        raw_df = load_dataset()
    except DatasetNotFoundError as error:
        print(error)
        raise SystemExit(1)
    df, cleaning_info = prepare_dataset(raw_df)
    print(f"  Removed identifier columns: {cleaning_info['identifier_columns_removed']}")
    print(f"  Removed duplicate rows: {cleaning_info['duplicate_rows_removed']}")

    print("Step 2 - Stratified 80/20 train-test split")
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    split_summary = describe_split(y_train, y_test)
    numeric_columns, categorical_columns = get_column_types(X_train)
    split_summary["numeric_columns"] = numeric_columns
    split_summary["categorical_columns"] = categorical_columns
    print(f"  Train: {split_summary['train_rows']} rows ({split_summary['train_churn_rate']:.2%} churn) | "
          f"Test: {split_summary['test_rows']} rows ({split_summary['test_churn_rate']:.2%} churn)")
    print(f"  Numerical features: {numeric_columns}")
    print(f"  Categorical features (one-hot encoded): {categorical_columns}")
    return {
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "numeric_columns": numeric_columns, "categorical_columns": categorical_columns,
        "cleaning_info": cleaning_info, "split_summary": split_summary,
    }


def run_model_comparison(model_keys, data=None, show=False):
    """--model mode: CV and test-set results for the chosen model(s).

    Saves everything under results/compare/<key>/ and never touches the
    official results in results/. `data` lets the notebook pass the data it
    has already loaded and split (the dictionary returned by load_and_split);
    `show=True` also displays the charts in the notebook. Returns the summary
    table (one row per model).
    """
    if data is None:
        data = load_and_split()
    X_train, X_test, y_train, y_test = data["X_train"], data["X_test"], data["y_train"], data["y_test"]
    pipelines = build_model_pipelines(data["numeric_columns"], data["categorical_columns"])

    missing = [key for key in model_keys if MODEL_KEYS[key] not in pipelines]
    if missing:
        print(f"The model(s) {missing} are switched off in src/config.py (INCLUDE_NEURAL_NETWORK).")
        raise SystemExit(1)

    rows = []
    for key in model_keys:
        name = MODEL_KEYS[key]
        folder = COMPARE_DIR / key
        folder.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {name} ===")

        cv_summary, _ = run_cross_validation({name: pipelines[name]}, X_train, y_train, verbose=False)
        cv = cv_summary.iloc[0]
        model, metrics, y_pred, y_score = fit_and_evaluate_on_test(pipelines[name], X_train, y_train, X_test, y_test)
        verify_metrics_against_confusion_matrix(metrics)

        print(f"  Cross-validation (training set, {config.N_SPLITS} folds): "
              f"F1 {cv['f1_mean']:.3f} ± {cv['f1_std']:.3f}   ROC-AUC {cv['roc_auc_mean']:.3f}")
        print(f"  Test set ({metrics['n_samples']} customers):  " + "  ".join(
            f"{METRIC_LABELS[m]} {format_metric(metrics[m])}" for m in METRIC_NAMES))
        print(f"  TN={metrics['tn']} FP={metrics['fp']} FN={metrics['fn']} TP={metrics['tp']}   "
              f"(caught {metrics['tp']} of {metrics['tp'] + metrics['fn']} churners)")

        plot_confusion_matrix(y_test, y_pred, name, folder / "test_confusion_matrix.png", show=show)
        plot_roc_curve(y_test, y_score, name, folder / "test_roc_curve.png", show=show)
        importance_df = compute_permutation_importance(model, X_test, y_test)
        importance_df.to_csv(folder / "permutation_importance.csv", index=False)
        plot_permutation_importance(importance_df, name, folder / "test_permutation_importance.png", show=show)
        save_json({
            "model": name,
            "note": "Comparison mode: for learning only. The official model is chosen by cross-validation.",
            "cv": {m: {"mean": float(cv[f"{m}_mean"]), "std": float(cv[f"{m}_std"])} for m in METRIC_NAMES},
            "test": metrics,
        }, folder / "metrics.json")
        print(f"  Saved to {folder.relative_to(config.PROJECT_ROOT)}/")

        rows.append({"model": name, **{f"cv_{m}": float(cv[f"{m}_mean"]) for m in METRIC_NAMES},
                     **{f"test_{m}": metrics[m] for m in METRIC_NAMES},
                     **{k: metrics[k] for k in ("tn", "fp", "fn", "tp")}})

    table = pd.DataFrame(rows)
    if len(rows) > 1:
        table.to_csv(COMPARE_DIR / "all_models.csv", index=False)
        print("\n=== All models: cross-validation F1 vs test-set scores ===")
        columns = ["cv_f1", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]
        print(table[["model"] + columns].to_string(
            index=False, formatters={column: format_metric for column in columns}))
        print(f"Saved to {(COMPARE_DIR / 'all_models.csv').relative_to(config.PROJECT_ROOT)}")

    print("\nReminder: these test-set numbers are for learning. The official model is chosen by "
          "cross-validation only (results/model_selection.json); results/ was not changed.")
    return table


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and evaluate the bank churn classifiers.",
        epilog="Without --model the full experiment runs and writes the official results to results/.",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_KEYS) + ["all"],
        help="Train only this model (or 'all') and show its cross-validation and test-set results. "
             "Results go to results/compare/ and the official results are not changed. "
             "Keys: logistic = Logistic Regression, tree = Decision Tree, knn = KNN, svm = SVM, "
             "mlp = Neural Network (MLP).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.model is None:
        run_full_experiment()
    elif args.model == "all":
        run_model_comparison(list(MODEL_KEYS))
    else:
        run_model_comparison([args.model])


def run_full_experiment():
    """The official experiment: compare all models, select by CV, test once."""
    config.ensure_output_dirs()
    results, figures = config.RESULTS_DIR, config.FIGURES_DIR

    data = load_and_split()
    X_train, X_test, y_train, y_test = data["X_train"], data["X_test"], data["y_train"], data["y_test"]
    numeric_columns, categorical_columns = data["numeric_columns"], data["categorical_columns"]
    cleaning_info, split_summary = data["cleaning_info"], data["split_summary"]

    print(f"Step 3 - Stratified {config.N_SPLITS}-fold cross-validation on the training set")
    pipelines = build_model_pipelines(numeric_columns, categorical_columns)
    cv_summary, cv_folds = run_cross_validation(pipelines, X_train, y_train)
    cv_summary.to_csv(results / "cv_results.csv", index=False)
    cv_folds.to_csv(results / "cv_fold_scores.csv", index=False)
    plot_cv_comparison(cv_summary, figures / "cv_model_comparison.png")
    plot_cv_heatmap(cv_summary, figures / "cv_scores_heatmap.png")
    plot_train_vs_validation(cv_summary, figures / "cv_train_vs_validation_f1.png")

    print("Step 4 - Underfitting vs overfitting: Decision Tree depth experiment")
    depth_df = run_tree_depth_experiment(numeric_columns, categorical_columns, X_train, y_train)
    depth_df.to_csv(results / "decision_tree_depth_curve.csv", index=False)
    plot_tree_depth_curve(depth_df, figures / "decision_tree_depth_curve.png")

    print("Step 5 - Select the model using cross-validation only")
    best_name, ranked = select_best_model(cv_summary)
    print(f"  Selected: {best_name} (highest mean CV {METRIC_LABELS[config.SELECTION_METRIC]})")

    print("Step 6 - Final evaluation on the untouched test set")
    final_model, test_metrics, y_pred, y_score = fit_and_evaluate_on_test(
        pipelines[best_name], X_train, y_train, X_test, y_test
    )
    verify_metrics_against_confusion_matrix(test_metrics)
    print("  Metric self-check passed: Accuracy/Precision/Recall/F1 match the confusion matrix.")
    for name in METRIC_NAMES:
        print(f"  {METRIC_LABELS[name]:<10} {format_metric(test_metrics[name])}")
    print(f"  TN={test_metrics['tn']} FP={test_metrics['fp']} FN={test_metrics['fn']} TP={test_metrics['tp']}")

    plot_confusion_matrix(y_test, y_pred, best_name, figures / "test_confusion_matrix.png")
    plot_roc_curve(y_test, y_score, best_name, figures / "test_roc_curve.png")

    print("Step 7 - Interpret the selected model (permutation importance)")
    importance_df = compute_permutation_importance(final_model, X_test, y_test)
    importance_df.to_csv(results / "permutation_importance.csv", index=False)
    plot_permutation_importance(importance_df, best_name, figures / "test_permutation_importance.png")

    print("Step 8 - Save the model and the result files")
    joblib.dump(final_model, config.MODEL_PATH)
    pd.DataFrame({"y_true": y_test.values, "y_pred": y_pred, "score": y_score}).to_csv(
        results / "test_predictions.csv", index=False
    )
    save_json(cleaning_info, results / "cleaning_summary.json")
    save_json(split_summary, results / "split_summary.json")
    save_json({
        "selected_model": best_name,
        "selection_metric": config.SELECTION_METRIC,
        "tie_break_metric": config.TIE_BREAK_METRIC,
        "additional_models_eligible": config.ALLOW_ADDITIONAL_MODEL_SELECTION,
        "ranking": ranked["model"].tolist(),
        "model_descriptions": MODEL_DESCRIPTIONS,
    }, results / "model_selection.json")
    save_json({"model": best_name, **test_metrics}, results / "test_metrics.json")
    write_results_summary(results / "results_summary.md", cleaning_info, split_summary,
                          cv_summary, best_name, test_metrics, importance_df)

    print(f"\nDone. Results are in {results}, charts in {figures}, model in {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
