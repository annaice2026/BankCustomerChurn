# Step-by-Step Guide: Bank Customer Churn Prediction

This guide is for someone who is new to machine learning. It explains **how to run** the project and **what each step means**. Read it from top to bottom the first time. A Persian version is in `docs/STEP_BY_STEP_GUIDE_FA.md`.

Contents:

1. [What the project does](#1-what-the-project-does)
2. [The dataset and the meaning of `Exited`](#2-the-dataset-and-the-meaning-of-exited)
3. [Required software](#3-required-software)
4. [Create and activate a virtual environment](#4-create-and-activate-a-virtual-environment)
5. [Install the dependencies](#5-install-the-dependencies)
6. [Download and place the dataset](#6-download-and-place-the-dataset)
7. [Open and run the Jupyter Notebook](#7-open-and-run-the-jupyter-notebook)
8. [Run the Python scripts from the terminal](#8-run-the-python-scripts-from-the-terminal)
9. [The preprocessing steps and why they are needed](#9-the-preprocessing-steps-and-why-they-are-needed)
10. [How each algorithm works](#10-how-each-algorithm-works)
11. [Train-test split and Stratified K-Fold Cross-Validation](#11-train-test-split-and-stratified-k-fold-cross-validation)
12. [How to read the metrics](#12-how-to-read-the-metrics)
13. [Where to find the results and how to read the charts](#13-where-to-find-the-results-and-how-to-read-the-charts)
14. [Common errors and troubleshooting](#14-common-errors-and-troubleshooting)
15. [Presentation preparation checklist](#15-presentation-preparation-checklist)

---

## 1. What the project does

Banks lose money when customers close their accounts and leave. This is called **customer churn**. If a bank knows in advance which customers are likely to leave, it can contact them, for example with a better offer, before they go.

This project trains computer programs (**machine-learning models**) on historical customer data where we already know who left. A model looks for patterns, for example "older, inactive customers leave more often", and then predicts for a new customer whether they will leave.

We train several different algorithms, compare them fairly and pick the most suitable one. In machine-learning terms this is **binary supervised classification**:

- **supervised:** we learn from examples where the correct answer (the *label*) is known;
- **classification:** the answer is a category, not a number;
- **binary:** there are exactly two categories, *leaves* or *stays*.

## 2. The dataset and the meaning of `Exited`

The data comes from Kaggle ("Churn Modelling"). The commonly reported version has about 10,000 customers (rows) and these columns:

| Column | Meaning | Used as a feature? |
|---|---|---|
| `RowNumber` | Row index in the file | No, identifier |
| `CustomerId` | Bank's customer number | No, identifier |
| `Surname` | Family name | No, identifier and personal data |
| `CreditScore` | Credit score | Yes |
| `Geography` | Country (text) | Yes, one-hot encoded |
| `Gender` | Gender (text) | Yes, one-hot encoded |
| `Age` | Age in years | Yes |
| `Tenure` | Years as a customer | Yes |
| `Balance` | Account balance | Yes |
| `NumOfProducts` | Number of bank products used | Yes |
| `HasCrCard` | Has a credit card (1 = yes) | Yes |
| `IsActiveMember` | Is an active customer (1 = yes) | Yes |
| `EstimatedSalary` | Estimated salary | Yes |
| **`Exited`** | **Target:** 1 = the customer **left**, 0 = **stayed** | This is what we predict |

`Exited = 1` is the **positive class**: it is the event we want to detect. "Positive" here does not mean "good". It means "the thing we are looking for".

> The project does not trust this table blindly. `python src/eda.py` compares the real file with it and reports any differences in `results/dataset_summary.json`.

## 3. Required software

- **Python 3.9 or newer.** Check with `python3 --version` (macOS/Linux) or `py --version` (Windows). Download Python from <https://www.python.org/downloads/>. On Windows, tick **"Add python.exe to PATH"** during installation.
- A terminal: **Terminal** on macOS/Linux, **PowerShell** on Windows.
- A web browser (Jupyter runs in the browser).
- Optional: VS Code, which can open the notebook directly.
- Microsoft PowerPoint, LibreOffice Impress or Google Slides to open the `.pptx` file.

## 4. Create and activate a virtual environment

A **virtual environment** is a private folder of Python packages just for this project. It keeps the project's package versions separate from everything else on your computer.

First, open a terminal **in the project folder**, the one that contains `README.md` and `requirements.txt`:

```bash
cd path/to/ml-project
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

When it is active, your prompt starts with `(.venv)`. Activate it again every time you open a new terminal. To leave it, type `deactivate`.

## 5. Install the dependencies

With the virtual environment active:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This installs pandas, NumPy, scikit-learn, matplotlib, seaborn, Jupyter and python-pptx. It takes a few minutes.

## 6. Download and place the dataset

1. Go to <https://www.kaggle.com/kmalit/bank-customer-churn-prediction/data> and sign in (a free account is enough).
2. Click **Download** and unzip the file.
3. Copy `Churn_Modelling.csv` into the project's `dataset/` folder, so it is at `dataset/Churn_Modelling.csv`.
4. Check that everything is ready:

```bash
python src/check_setup.py
```

Every line should show `[OK]` and the last line should say `everything is ready.`

## 7. Open and run the Jupyter Notebook

The notebook `notebooks/bank_churn_analysis.ipynb` is the main learning walkthrough. It mixes explanations, code and charts.

```bash
jupyter notebook notebooks/bank_churn_analysis.ipynb
```

Your browser opens. Then:

1. Choose **Kernel → Restart Kernel and Run All Cells** (or **Run → Run All Cells**).
2. Wait. The cross-validation cell takes a minute or two. A cell is still running while it shows `[*]`.
3. Scroll through and read the explanations next to the results.

To run the whole notebook from the terminal without opening a browser (the results are saved into the notebook file):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/bank_churn_analysis.ipynb
```

> In VS Code, open the `.ipynb` file, click **Select Kernel** at the top right and choose the `.venv` Python interpreter.

**Trying a single algorithm in the notebook.** The notebook version of `--model` is the `MODEL_TO_TRY` setting in the Setup cell (section 1). Set it to `"logistic"`, `"tree"`, `"knn"`, `"svm"`, `"mlp"` or `"all"` and run all cells again. Section 17 then shows that model's cross-validation and test-set results with its charts, and saves them to `results/compare/` without changing the official results. With the default `None`, section 17 is skipped.

## 8. Run the Python scripts from the terminal

The scripts do the same work as the notebook, without the explanations. Run them **from the project root** in this order:

```bash
python src/check_setup.py                  # optional: check Python, packages and dataset
python src/eda.py                          # explore the data, save EDA charts
python src/train.py                        # cross-validation, model selection, final test
python presentation/build_presentation.py  # build the PowerPoint from the real results
python presentation/build_presentation_fa.py  # optional: build the Persian (Farsi) version
```

The Persian deck (`presentation/Bank_Customer_Churn_Presentation_FA.pptx`) has the same slides and numbers, laid out right to left. It uses the Tahoma font, which includes Persian letters and comes with Windows and macOS. To use another installed Persian font, such as B Nazanin or Vazirmatn, change `PERSIAN_FONT` at the top of `presentation/build_presentation_fa.py`. Its charts are redrawn with Persian titles, labels and digits by `src/charts_fa.py`, which the builder runs automatically, and saved to `results/figures_fa/`. Metric names such as Accuracy and Recall stay in English. To redraw only the Persian charts, run `python src/charts_fa.py`.

The Persian deck has one extra backup slide (14) that compares all five models on the test set, using the numbers from `python src/train.py --model all`. The builder creates them automatically if needed. The slide says clearly that the official model was chosen by cross-validation and that the table is for learning; it is useful if someone asks "why not the SVM, it scored higher on the test set?".

To build a separate **exploration deck** whose result slides (9-11) show another model, use `--model` with the same keys as `train.py`:

```bash
python presentation/build_presentation_fa.py --model svm   # creates Bank_Customer_Churn_Presentation_FA_svm.pptx
```

Every slide that shows that model carries an amber "exploration version - not the official selection" label, and the official deck is not changed. Exploration decks are git-ignored. Present the official deck; use exploration decks to study how the other models behave.

`train.py` prints its progress as Steps 1-8 and ends with `Done.`

### Trying out a single algorithm

To see how one algorithm does on its own, including on the test set, use `--model`:

```bash
python src/train.py --model svm    # one model
python src/train.py --model all    # every model, side by side
```

The keys are `logistic` (Logistic Regression), `tree` (Decision Tree), `knn` (KNN), `svm` (SVM) and `mlp` (Neural Network). For each model it prints the cross-validation scores, the test-set scores and TP/FP/TN/FN, and saves the metrics, confusion matrix, ROC curve and feature importance to `results/compare/<key>/`. With `all`, a summary table is also saved to `results/compare/all_models.csv`.

This mode **never changes the official results** in `results/`, so the report and presentations are not affected. It is for learning: picking the final model *because* of its test-set score would make that score look better than it really is (see section 11). The official model is still chosen by cross-validation. `results/compare/` is git-ignored.

## 9. The preprocessing steps and why they are needed

| Step | What happens | Why |
|---|---|---|
| Inspect shape, types and statistics | Look at rows, columns, data types, min/max/mean | Understand the data before modelling |
| Check missing values | Count empty cells per column | Most models cannot handle empty cells |
| Check duplicates | Count identical rows and remove them | The same row in both the training and test set would make the test too easy |
| Check suspicious values | e.g. age below 18, negative balance, binary columns not 0/1 | Detect data errors |
| Inspect outliers | Box plots and the 1.5 × IQR rule | Extreme values may be errors **or** real customers. Here they are real (e.g. older customers), so they are **kept**. Deleting real customers would bias the model |
| Drop identifiers | Remove `RowNumber`, `CustomerId`, `Surname` | They only label a customer. A model could memorise them, but they say nothing about behaviour, so they would not help with new customers (and `Surname` is personal data) |
| Separate X and y | `X` = features, `y` = `Exited` | Models learn a mapping from X to y |
| Stratified train-test split | 80% training, 20% test, same churn share | See section 11 |
| One-Hot Encoding | `Geography` → `Geography_France`, `Geography_Germany`, `Geography_Spain` (0/1 each) | Models need numbers. Numbering countries 1, 2, 3 would wrongly suggest an order |
| Scaling (standardisation) | Each numerical column gets mean 0 and standard deviation 1 | `Balance` is in the tens of thousands and `Tenure` in single digits. KNN and SVM measure distances, and Logistic Regression and neural networks weigh features, so without scaling large-valued features would dominate. Decision trees do not need scaling |
| Missing-value imputation | Fill gaps with the median (numbers) or most frequent value (text) | A safety net. It only changes anything if the file has gaps |
| `Pipeline` + `ColumnTransformer` | Bundle all steps that *learn* from data together with the model | Prevents **data leakage** (see below) |

**What is data leakage?** Scaling learns a mean and a standard deviation. If you learn them from *all* the data, information from the test rows sneaks into training, and the test score becomes too optimistic. In a scikit-learn `Pipeline`, the scaler and encoder are fitted **only** on the training part, including inside each cross-validation fold. The validation fold and the test set stay truly unseen.

## 10. How each algorithm works

**Logistic Regression.** It gives each feature a weight, adds up *weight × value* and squeezes the result through an S-shaped curve (the *sigmoid*) into a probability between 0 and 1. If the probability is above 0.5, it predicts "leaves". It is simple, fast and easy to interpret, which makes it a good baseline. Despite its name, it is a **classification** method. (Linear Regression, which predicts a continuous number, is not used here.)

**Decision Tree.** It learns a flow-chart of yes/no questions such as "Is Age > 42?" → "Is IsActiveMember = 0?" → "leaves". At each step it picks the question that best separates churners from stayers. Very deep trees memorise the training data (overfitting), so we limit the depth to 5. Trees are easy to explain and need no scaling.

**K-Nearest Neighbors (KNN).** To classify a customer, it finds the 15 most similar customers in the training data (the nearest ones by distance) and takes a majority vote. It does not really "train"; it remembers the training data. Scaling is essential because the algorithm is built on distances.

**Support Vector Machine (SVM).** It looks for the boundary that separates the two classes with the **widest possible margin**. With the RBF kernel, the boundary can be curved, which lets it capture non-linear patterns. It works well on medium-sized tabular data and needs scaling.

**Neural Network (MLP), the additional model.** A multilayer perceptron passes the features through layers of small units (*neurons*). Each neuron computes a weighted sum followed by an activation function. Ours has two hidden layers with 32 and 16 neurons and is trained with back-propagation. It can learn complex patterns but is harder to interpret. It is reported for comparison. By default the final model is chosen among the four main algorithms.

**Why not K-Means or K-Medoids?** They are **unsupervised clustering** methods. They group similar customers without using `Exited`, so their results cannot be compared with classifiers that predict `Exited`.

## 11. Train-test split and Stratified K-Fold Cross-Validation

**Train-test split.** We hide 20% of the customers (the **test set**) and train only on the other 80% (the **training set**). At the very end we check how well the final model predicts the hidden customers. This simulates new, unseen customers. `stratify=y` keeps the churn share the same in both parts. Without it, one part could get noticeably more churners by chance. `random_state=42` makes the split identical every run.

**Stratified 5-Fold Cross-Validation.** A single split can be lucky or unlucky. So **inside the training set** we:

1. cut the training data into 5 equal folds, each with the same churn share (*stratified*);
2. train on 4 folds and validate on the 5th;
3. repeat 5 times, so every fold is the validation fold once;
4. report the **mean** score, and the **standard deviation** to show how stable it is.

Every model uses **exactly the same folds**, so the comparison is fair. We pick the model with the best **mean CV F1-score**. Only then do we use the test set, **once**, to confirm the result. Using the test set to choose the model would make its score over-optimistic.

**Underfitting and overfitting.** A model that is too simple scores poorly on both training and validation data (**underfitting**). A model that is too complex memorises the training data: a high training score but a clearly lower validation score (**overfitting**). The chart `decision_tree_depth_curve.png` shows both: as the tree gets deeper, the training score keeps rising while the validation score peaks and then falls.

## 12. How to read the metrics

Everything starts with the **confusion matrix**. For each test customer, we compare the prediction with what really happened:

|  | Predicted: stays (0) | Predicted: leaves (1) |
|---|---|---|
| **Actually stayed (0)** | **TN**, true negative: correctly left alone | **FP**, false positive: false alarm |
| **Actually left (1)** | **FN**, false negative: churner missed | **TP**, true positive: churner caught |

| Metric | Formula | Question it answers |
|---|---|---|
| **Accuracy** | (TP + TN) / all | What share of all predictions is correct? |
| **Precision** | TP / (TP + FP) | Of the customers we flagged as leaving, how many really left? |
| **Recall** | TP / (TP + FN) | Of the customers who really left, how many did we catch? |
| **F1-score** | 2 × Precision × Recall / (Precision + Recall) | A single score that is only high when **both** precision and recall are high |
| **ROC-AUC** | Area under the ROC curve | How well does the model *rank* churners above stayers? 0.5 = random guessing, 1.0 = perfect |

**Why Accuracy is not enough.** Most customers stay. A useless model that always says "stays" already reaches an accuracy equal to the share of stayers (about 80% in the commonly reported data), yet it finds **no** churners. That is why we choose the model by F1 and always look at Recall and Precision.

**The business trade-off.** A missed churner (FN) means a lost customer. A false alarm (FP) means a retention offer sent to someone who would have stayed anyway. Catching more churners (higher Recall) usually also creates more false alarms (lower Precision). The bank has to choose the balance based on what each error costs. This can be adjusted by changing the decision threshold (default 0.5), which is suggested as future work.

**ROC curve.** It plots the True Positive Rate (= Recall) against the False Positive Rate for every possible threshold. The closer the curve bends toward the top-left corner, the better. The dashed diagonal is random guessing.

## 13. Where to find the results and how to read the charts

Everything is generated in `results/`. Nothing there is written by hand.

| File | What it shows | How to read it |
|---|---|---|
| `results/results_summary.md` | All key results in one place | Start here |
| `results/dataset_summary.json` | Rows, columns, schema check, missing values, duplicates, churn rate, suspicious values | `[CHECK]` items need attention |
| `results/cv_results.csv` | Mean ± std of each metric per model (5-fold CV) | Higher is better. A small std means a stable model |
| `results/test_metrics.json` | Final test metrics and TP/FP/TN/FN | The honest estimate for new customers |
| `figures/eda_target_distribution.png` | Number of stayers vs leavers | Shows the class imbalance |
| `figures/eda_numeric_distributions.png` | Histograms split by churn | Where the orange (exited) part is large, churn is common |
| `figures/eda_churn_rate_by_category.png` | Churn rate per category | Bars above the dashed line churn more than average |
| `figures/eda_outlier_boxplots.png` | Box plots | Dots beyond the whiskers are potential outliers |
| `figures/eda_correlation_heatmap.png` | Correlations | Close to ±1 = strong linear relationship, 0 = none |
| `figures/cv_model_comparison.png`, `cv_scores_heatmap.png` | All models and all CV metrics | Compare F1 and ROC-AUC first |
| `figures/cv_train_vs_validation_f1.png` | Training vs validation F1 | A large gap = overfitting |
| `figures/decision_tree_depth_curve.png` | Underfitting → overfitting | The best depth is where validation F1 peaks |
| `figures/test_confusion_matrix.png` | TN, FP, FN, TP of the chosen model on the test set | Rows = truth, columns = prediction |
| `figures/test_roc_curve.png` | ROC curve and AUC | Further from the diagonal = better |
| `figures/test_permutation_importance.png` | Which features the model relies on | Longer bar = bigger F1 drop when shuffled. This shows association, not cause |
| `results/best_model.joblib` | Saved pipeline | Load with `joblib.load(...)` (see the end of the notebook) |

## 14. Common errors and troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'pandas'` (or `sklearn`, `pptx`, ...) | Packages not installed, or the virtual environment is not active | Activate `.venv` (section 4), then `pip install -r requirements.txt` |
| `The dataset CSV file was not found` | CSV missing or in the wrong folder | Put it at `dataset/Churn_Modelling.csv` (section 6) |
| `Several CSV files were found` | More than one CSV in `dataset/` | Rename the right file to `Churn_Modelling.csv` |
| `python: can't open file 'src/train.py'` | The terminal is not in the project root | `cd` into the folder that contains `README.md`, then retry |
| `python` not found (Windows) | Python is not on PATH | Use `py` instead of `python`, or reinstall Python with "Add to PATH" ticked |
| `python3 -m venv` fails with "ensurepip is not available" (Ubuntu/Debian) | The venv module is not installed | `sudo apt install python3-venv` (or `python3.12-venv`) |
| PowerShell: "running scripts is disabled on this system" | Execution policy blocks `Activate.ps1` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again |
| Notebook: `ModuleNotFoundError` although packages are installed | The notebook uses a different Python (kernel) | Start Jupyter from the activated `.venv`, or choose the `.venv` kernel. If needed, run `python -m ipykernel install --user --name churn-venv` and select "churn-venv" |
| Notebook: `No module named 'config'` | The notebook could not find `src/` | Open it from the project root or from `notebooks/`, and run the cells from the top |
| `ConvergenceWarning` | A model needed more iterations | Harmless. The scripts already silence it during training |
| The `.pptx` still shows yellow PLACEHOLDER boxes | Built before the experiment ran | Run `python src/eda.py` and `python src/train.py`, then `python presentation/build_presentation.py` again |
| `PermissionError` when saving the `.pptx` | The file is open in PowerPoint | Close it and run the script again |

## 15. Presentation preparation checklist

**Before building the slides**

- [ ] `python src/check_setup.py` shows everything `[OK]`.
- [ ] `python src/eda.py` and `python src/train.py` ran without errors. `train.py` printed `Metric self-check passed`.
- [ ] `python presentation/build_presentation.py` printed `All result slides contain real results` and no `WARNING - placeholders`.
- [ ] Open `presentation/Bank_Customer_Churn_Presentation.pptx` and check every slide. The title slide must say **Anna Elahi**.
- [ ] If you present in Persian, run `python presentation/build_presentation_fa.py` and check `presentation/Bank_Customer_Churn_Presentation_FA.pptx` the same way, especially that the text reads right to left.
- [ ] Compare the numbers on slides 9-11 with `results/results_summary.md`.
- [ ] Copy the tables from `results/results_summary.md` into the Results section of `report/project_report.md`, and update the Discussion.
- [ ] If you re-run the experiment and the numbers change, update the Persian report `report/project_report_fa.md` and the Persian guide `docs/STEP_BY_STEP_GUIDE_FA.md` too. They are hand translations and are not regenerated automatically.
- [ ] Open the course PDF and confirm the pages listed in `docs/COURSE_MATERIAL_CHECK.md`.

**Content you should be able to explain without notes**

- [ ] What churn is and why `Exited = 1` is the positive class.
- [ ] Why `RowNumber`, `CustomerId` and `Surname` were removed.
- [ ] Why One-Hot Encoding is used and why scaling matters for KNN, SVM and Logistic Regression.
- [ ] What data leakage is and how the Pipeline prevents it.
- [ ] The difference between the test set and cross-validation, and why the test set is used only once.
- [ ] TP, FP, TN and FN for *your* confusion matrix, with the actual numbers.
- [ ] Why Accuracy is misleading here (the "always predicts stays" baseline).
- [ ] Why F1 was used to choose the model, and the Precision/Recall trade-off for the bank.
- [ ] Why K-Means / K-Medoids and Linear Regression were not used.
- [ ] One example of overfitting (the Decision Tree depth chart in the appendix).

**Rehearsal**

- [ ] Rehearse aloud with a timer. Aim for about 1 minute per slide (10-12 minutes in total).
- [ ] Use the speaker notes in the `.pptx` (View → Notes) as reminders.
- [ ] Prepare answers to likely questions: "How would you improve Recall?" (lower the decision threshold or use class weights), "Why not Random Forest?" (not covered in the course; future work), "Is the model fair?" (Gender and Geography are features; this is worth checking in future work).
- [ ] Bring the `.pptx` on a USB stick **and** as a PDF export, in case PowerPoint fonts differ.
