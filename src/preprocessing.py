"""
Data preparation: cleaning, feature/target separation, train-test split and
the scikit-learn preprocessing pipeline.

Key idea - avoiding data leakage
--------------------------------
Steps that *learn* something from the data (the median used to fill a missing
value, the mean and standard deviation used for scaling, the list of
categories used for one-hot encoding) are placed inside a scikit-learn
`ColumnTransformer`, which in turn is placed inside a `Pipeline` together with
the model. When the pipeline is fitted, these steps learn only from the rows
they are fitted on. During cross-validation that means they learn only from
the training folds, never from the validation fold or the test set.
"""

from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


def prepare_dataset(raw_df):
    """Basic cleaning that does not learn anything from the data.

    1. Remove rows whose target value is missing (they cannot be used to learn).
    2. Remove exact duplicate rows, so the same customer record cannot end up
       in both the training set and the test set.
    3. Remove identifier columns (RowNumber, CustomerId, Surname). They label
       a customer but do not describe behaviour, so a model could only
       memorise them, which would not generalise to new customers.

    Returns the cleaned DataFrame and a dictionary describing what was removed.
    """
    df = raw_df.copy()

    rows_before = len(df)
    df = df.dropna(subset=[config.TARGET_COLUMN])
    rows_missing_target = rows_before - len(df)

    rows_before = len(df)
    df = df.drop_duplicates()
    duplicates_removed = rows_before - len(df)

    id_columns_present = [column for column in config.ID_COLUMNS if column in df.columns]
    df = df.drop(columns=id_columns_present)

    df[config.TARGET_COLUMN] = df[config.TARGET_COLUMN].astype(int)
    df = df.reset_index(drop=True)

    info = {
        "rows_missing_target_removed": int(rows_missing_target),
        "duplicate_rows_removed": int(duplicates_removed),
        "identifier_columns_removed": id_columns_present,
        "rows_after_cleaning": int(len(df)),
        "columns_after_cleaning": list(df.columns),
    }
    return df, info


def split_features_target(df):
    """Separate the input features (X) from the target column (y)."""
    X = df.drop(columns=[config.TARGET_COLUMN])
    y = df[config.TARGET_COLUMN].astype(int)
    return X, y


def get_column_types(X):
    """Split feature names into numerical and categorical (text) columns."""
    numeric_columns = [column for column in X.columns if is_numeric_dtype(X[column])]
    categorical_columns = [column for column in X.columns if column not in numeric_columns]
    return numeric_columns, categorical_columns


def build_preprocessor(numeric_columns, categorical_columns, scale_numeric=True):
    """Build the ColumnTransformer that prepares raw features for a model.

    Numerical columns:
        - fill missing values with the median of the training data
        - optionally standardise them (mean 0, standard deviation 1). Scaling
          matters for Logistic Regression, KNN, SVM and neural networks, which
          compare or combine feature values directly. Decision trees split on
          one feature at a time, so they do not need scaling.

    Categorical columns (e.g. Geography, Gender):
        - fill missing values with the most frequent category
        - One-Hot Encode them: one 0/1 column per category. Categories that
          appear only in new data are ignored instead of causing an error.
    """
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ]

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), numeric_columns),
            ("categorical", Pipeline(categorical_steps), categorical_columns),
        ]
    )


def split_train_test(X, y):
    """Stratified 80/20 train-test split with a fixed random seed.

    `stratify=y` keeps the share of churners the same in both parts, which is
    important because churners are the minority class.
    """
    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )


def describe_split(y_train, y_test):
    """Summarise the sizes and churn rates of the training and test sets."""
    return {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "train_churn_rate": float(y_train.mean()),
        "test_churn_rate": float(y_test.mean()),
        "test_size": config.TEST_SIZE,
        "random_state": config.RANDOM_STATE,
        "stratified": True,
    }
