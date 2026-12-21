"""
Loading the bank churn CSV file.

The functions here find the CSV in the `dataset/` folder, load it with pandas,
run a few basic sanity checks and compare its columns with the schema that is
usually reported for this Kaggle dataset.
"""

from pathlib import Path

import pandas as pd

import config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the CSV file is not in the dataset/ folder."""


DOWNLOAD_INSTRUCTIONS = f"""
The dataset CSV file was not found.

Expected location:
    {config.DATASET_PATH}

How to get it:
  1. Open https://www.kaggle.com/kmalit/bank-customer-churn-prediction/data
     (sign in to Kaggle; a free account is enough).
  2. Click "Download" and unzip the archive.
  3. Copy the file "Churn_Modelling.csv" into the "dataset" folder of this
     project, so the path above exists.
  4. Run the command again.

See dataset/README.md for more details.
"""


def find_dataset_path():
    """Return the path of the dataset CSV, or raise DatasetNotFoundError.

    The preferred file name is `Churn_Modelling.csv`. If that file does not
    exist but exactly one other CSV file is in `dataset/`, that file is used.
    """
    if config.DATASET_PATH.exists():
        return config.DATASET_PATH

    csv_files = sorted(config.DATASET_DIR.glob("*.csv"))
    if len(csv_files) == 1:
        return csv_files[0]
    if len(csv_files) > 1:
        names = ", ".join(path.name for path in csv_files)
        raise DatasetNotFoundError(
            f"Several CSV files were found in {config.DATASET_DIR}: {names}.\n"
            f"Rename the bank churn file to '{config.DATASET_FILENAME}' "
            "so the project knows which one to use."
        )
    raise DatasetNotFoundError(DOWNLOAD_INSTRUCTIONS)


def load_dataset(path=None):
    """Load the churn CSV into a pandas DataFrame and check the target column."""
    csv_path = Path(path) if path is not None else find_dataset_path()
    df = pd.read_csv(csv_path)

    # Remove accidental spaces around column names, e.g. " Age" -> "Age".
    df.columns = [str(column).strip() for column in df.columns]

    if config.TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"The target column '{config.TARGET_COLUMN}' is not in {csv_path.name}. "
            f"Columns found: {list(df.columns)}"
        )

    target_values = set(df[config.TARGET_COLUMN].dropna().unique().tolist())
    if not target_values.issubset({0, 1}):
        raise ValueError(
            f"The target column '{config.TARGET_COLUMN}' should only contain 0 and 1, "
            f"but it contains: {sorted(target_values, key=str)}"
        )

    print(f"Loaded {csv_path.name}: {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def compare_with_expected_schema(df):
    """Compare the real columns with the commonly reported schema.

    Returns a dictionary listing columns that are missing from the file and
    columns that the file has in addition to the expected ones.
    """
    actual = list(df.columns)
    missing = [column for column in config.EXPECTED_COLUMNS if column not in actual]
    extra = [column for column in actual if column not in config.EXPECTED_COLUMNS]
    return {
        "expected_columns": config.EXPECTED_COLUMNS,
        "actual_columns": actual,
        "missing_columns": missing,
        "extra_columns": extra,
        "matches_expected": not missing and not extra,
    }


if __name__ == "__main__":
    try:
        data = load_dataset()
    except DatasetNotFoundError as error:
        print(error)
        raise SystemExit(1)
    print(data.head())
    print(compare_with_expected_schema(data))
