# Bank Customer Churn Prediction Using and Comparing Machine-Learning Algorithms

University machine-learning project by **Anna Elahi**.

The project predicts whether a bank customer will leave the bank (`Exited = 1`) or stay (`Exited = 0`). It compares **Logistic Regression**, a **Decision Tree**, **K-Nearest Neighbors** and a **Support Vector Machine**, plus a small **neural network (MLP)** as an additional model, using scikit-learn.

- **Task:** binary supervised classification
- **Dataset:** [Kaggle: Churn Modelling / Bank Customer Churn Prediction](https://www.kaggle.com/kmalit/bank-customer-churn-prediction/data) (you download it yourself, see below)
- **Method:** stratified 80/20 train-test split, then Stratified 5-Fold Cross-Validation on the training set. The model with the best mean CV F1-score is chosen and evaluated once on the untouched test set.

Beginners should start with the **[step-by-step guide](docs/STEP_BY_STEP_GUIDE.md)** ([Persian version](docs/STEP_BY_STEP_GUIDE_FA.md)).

## Repository structure

```text
ml-project/
├── dataset/
│   └── README.md                  how to download Churn_Modelling.csv (CSV not included)
├── notebooks/
│   └── bank_churn_analysis.ipynb  main learning walkthrough
├── src/
│   ├── config.py                  paths, random seed, settings
│   ├── check_setup.py             checks Python, packages and the dataset
│   ├── data_loader.py             loads the CSV, checks the schema
│   ├── eda.py                     exploratory data analysis (script)
│   ├── preprocessing.py           cleaning, split, ColumnTransformer
│   ├── train.py                   cross-validation, model selection, test evaluation (script)
│   ├── charts_fa.py               Persian versions of the presentation charts
│   └── evaluate.py                metrics, metric self-check, charts
├── results/                       generated metrics, charts and the trained model
├── docs/
│   ├── STEP_BY_STEP_GUIDE.md      beginner guide: running and understanding the project
│   ├── STEP_BY_STEP_GUIDE_FA.md   the same guide in Persian
│   └── COURSE_MATERIAL_CHECK.md   which topics were verified in the course slides
├── report/
│   ├── project_report.md          academic-style report
│   └── project_report_fa.md       the same report in Persian
├── presentation/
│   ├── build_presentation.py      builds the .pptx from the real results
│   ├── build_presentation_fa.py   builds the Persian (Farsi) version of the deck
│   ├── SLIDES_OUTLINE.md          slide-by-slide text version of the deck
│   ├── Bank_Customer_Churn_Presentation.pptx      (created by build_presentation.py)
│   └── Bank_Customer_Churn_Presentation_FA.pptx   (Persian, created by build_presentation_fa.py)
├── requirements.txt
└── README.md
```

## Prerequisites

- Python **3.9 or newer** (developed with 3.12)
- About 500 MB of disk space for the packages
- A free Kaggle account to download the dataset

## Installation

macOS / Linux:

```bash
cd ml-project
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
cd ml-project
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> On Debian/Ubuntu, if `python3 -m venv` fails with "ensurepip is not available", first run `sudo apt install python3-venv` (or `python3.12-venv`).

## Dataset

Download `Churn_Modelling.csv` from Kaggle and save it as `dataset/Churn_Modelling.csv`. See [dataset/README.md](dataset/README.md) for the detailed steps. Then check everything:

```bash
python src/check_setup.py
```

## Running the project

Run all commands from the project root, with the virtual environment active.

```bash
python src/eda.py                          # 1. explore the data  -> results/, results/figures/eda_*.png
python src/train.py                        # 2. train, compare, select, test -> results/
python presentation/build_presentation.py  # 3. build the PowerPoint from the real results
python presentation/build_presentation_fa.py  # optional: Persian (Farsi) version of the deck
python presentation/build_presentation_fa.py --model svm  # optional: Persian exploration deck for one model
```

To look at one algorithm on its own (cross-validation and test-set results, saved to `results/compare/` without changing the official results):

```bash
python src/train.py --model svm   # keys: logistic, tree, knn, svm, mlp, all
```

In the notebook, set `MODEL_TO_TRY` in the Setup cell to the same keys; section 17 then shows the results.

Or work through the notebook, which runs the same steps with explanations:

```bash
jupyter notebook notebooks/bank_churn_analysis.ipynb
```

To run the whole notebook from the terminal:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/bank_churn_analysis.ipynb
```

## Outputs

| Location | Contents |
|---|---|
| `results/results_summary.md` | All key results in one Markdown file, ready to paste into the report |
| `results/cv_results.csv` | Mean and standard deviation of every metric for every model (5-fold CV) |
| `results/test_metrics.json` | Test-set metrics and the confusion matrix of the selected model |
| `results/figures/` | All charts (EDA, CV comparison, confusion matrix, ROC curve, ...) |
| `results/best_model.joblib` | The trained pipeline (preprocessing + model) |
| `presentation/Bank_Customer_Churn_Presentation.pptx` | The presentation, built from the real results |
| `presentation/Bank_Customer_Churn_Presentation_FA.pptx` | The same presentation in Persian (right-to-left), plus a backup slide comparing all models on the test set |
| `results/figures_fa/` | Persian versions of the charts used in the Persian deck |

The random seed is `42` (`src/config.py`), so every run gives the same results.

## Course material

The course slides (`1_30423198638.pdf`) were checked for the topics used here. See [docs/COURSE_MATERIAL_CHECK.md](docs/COURSE_MATERIAL_CHECK.md).
