"""
Central project settings.

Every other module imports its paths and constants from here, so there is
exactly one place to change the random seed, the split size or a folder name.
All paths are built relative to the project root, so the code works no matter
which folder you start Python from.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folders and files
# ---------------------------------------------------------------------------
# This file lives in <project>/src/config.py, so the project root is two
# levels up from this file.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
DATASET_FILENAME = "Churn_Modelling.csv"
DATASET_PATH = DATASET_DIR / DATASET_FILENAME

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODEL_PATH = RESULTS_DIR / "best_model.joblib"

# ---------------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------------
# A fixed random seed makes every "random" step (data split, fold assignment,
# model initialisation) repeat exactly the same way on every run.
RANDOM_STATE = 42

# 80% of the rows are used for training, 20% are locked away for the final test.
TEST_SIZE = 0.20

# Number of folds for Stratified K-Fold Cross-Validation.
N_SPLITS = 5

# The column we want to predict: 1 = customer left the bank, 0 = stayed.
TARGET_COLUMN = "Exited"
POSITIVE_LABEL = 1

# Columns that identify a customer but carry no predictive information.
ID_COLUMNS = ["RowNumber", "CustomerId", "Surname"]

# The schema that is commonly reported for this Kaggle dataset. The real CSV
# is compared against this list and any difference is reported (we never
# assume the file matches it).
EXPECTED_COLUMNS = [
    "RowNumber",
    "CustomerId",
    "Surname",
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited",
]

# The metric used to choose the final model from the cross-validation results.
# F1 balances Precision and Recall for the churn class, which matters more
# here than Accuracy because the classes are imbalanced. ROC-AUC breaks ties.
SELECTION_METRIC = "f1"
TIE_BREAK_METRIC = "roc_auc"

# The neural network (MLPClassifier) is an *additional* model. Neural
# networks, including the Multilayer Perceptron, are covered in the course
# slides (see docs/COURSE_MATERIAL_CHECK.md). The project brief asks for four
# main algorithms, so by default the MLP is reported as an extra benchmark and
# the final model is chosen from the four main algorithms only. Set the second
# flag to True to let the MLP compete for selection as well.
INCLUDE_NEURAL_NETWORK = True
ALLOW_ADDITIONAL_MODEL_SELECTION = False


def ensure_output_dirs():
    """Create the results folders if they do not exist yet."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
