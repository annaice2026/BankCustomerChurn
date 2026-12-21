# results/

This folder is filled automatically. Nothing in it is written by hand.

| Created by | Files |
|---|---|
| `python src/eda.py` | `dataset_summary.json`, `descriptive_statistics.csv`, `outlier_summary.csv`, `figures/eda_*.png` |
| `python src/train.py` | `cv_results.csv`, `cv_fold_scores.csv`, `decision_tree_depth_curve.csv`, `model_selection.json`, `test_metrics.json`, `test_predictions.csv`, `permutation_importance.csv`, `cleaning_summary.json`, `split_summary.json`, `results_summary.md`, `best_model.joblib`, `figures/cv_*.png`, `figures/decision_tree_depth_curve.png`, `figures/test_*.png` |
| `python src/train.py --model <key>` | `compare/<key>/` and `compare/all_models.csv` - exploratory single-model results; the official files above are not changed (git-ignored) |
| `python src/charts_fa.py` (also run by `presentation/build_presentation_fa.py`) | `figures_fa/*.png` - Persian versions of the presentation charts |

Running the notebook `notebooks/bank_churn_analysis.ipynb` creates the same files.
