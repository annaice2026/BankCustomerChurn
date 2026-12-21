# dataset/

Place the dataset CSV file in this folder. It is **not** included in the repository: Kaggle requires you to sign in to download it, and its terms of use do not allow redistributing it here.

## How to download it

1. Open the Kaggle page: <https://www.kaggle.com/kmalit/bank-customer-churn-prediction/data>
2. Sign in, or create a free Kaggle account.
3. Click **Download**. You get a `.zip` archive.
4. Unzip the archive.
5. Copy **`Churn_Modelling.csv`** into this folder:

```text
dataset/
├── README.md
└── Churn_Modelling.csv   <- put it here
```

6. Check it from the project root:

```bash
python src/check_setup.py
```

## Notes

- The code looks for `dataset/Churn_Modelling.csv`. If that file is missing but this folder contains exactly **one** other `.csv` file, that file is used instead. If there are several CSV files, rename the right one to `Churn_Modelling.csv`.
- Do not change the file. All cleaning happens in code (`src/preprocessing.py`), so it is reproducible.
- The commonly reported schema has 10,000 rows and 14 columns: `RowNumber`, `CustomerId`, `Surname`, `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`, `Exited`. The project does **not** assume this. `python src/eda.py` compares the real file with this list and writes the differences to `results/dataset_summary.json` (`schema_check`).
- Other Kaggle variants of this dataset add extra columns, for example `Complain`. The EDA flags any feature that is almost identical to the target as possible **target leakage**. Check such a column before you use it.

## Status of this repository

You added `Churn_Modelling.csv` from Kaggle yourself. It was checked by `python src/eda.py`: 10,000 rows, 14 columns, exactly the expected schema, with no missing values and no duplicates. The CSV is git-ignored and is not committed.
