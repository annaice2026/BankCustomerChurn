# Bank Customer Churn Prediction Using and Comparing Machine-Learning Algorithms

**Author:** Anna Elahi
**Course:** Machine Learning (university project)

> **Status of results:** all results come from an actual run of `python src/eda.py` and `python src/train.py` on the real Kaggle dataset (see `results/`). No numbers in this report were invented.

---

## Abstract

Customer churn, the loss of existing customers, directly reduces a bank's revenue. This project treats churn prediction as a binary supervised classification problem on the publicly available Kaggle "Churn Modelling" dataset, where the target `Exited` shows whether a customer left the bank. Four classification algorithms taught in the course are compared: Logistic Regression, Decision Tree, K-Nearest Neighbors and Support Vector Machine. A multilayer-perceptron neural network is included as an additional benchmark. All models share the same scikit-learn preprocessing pipeline (one-hot encoding and standardisation, fitted only on training data) and the same stratified 80/20 train-test split. They are compared with Stratified 5-Fold Cross-Validation on the training set using Accuracy, Precision, Recall, F1-score and ROC-AUC. The model with the highest mean cross-validation F1-score is selected and evaluated once on the held-out test set. The Decision Tree achieved the highest mean cross-validation F1-score among the four main algorithms (0.514, practically tied with the SVM at 0.511). On the test set it reached an Accuracy of 0.856, Precision of 0.787, Recall of 0.400, F1-score of 0.531 and ROC-AUC of 0.842. Age and the number of products were the most influential features.

## 1. Introduction and problem statement

Banks compete for customers, and acquiring a new customer is generally more expensive than retaining an existing one. If a bank can identify customers who are likely to leave *before* they do, it can target retention measures, such as personal contact or better conditions, at those customers.

**Problem statement.** Given a customer's demographic and account information, predict whether the customer will leave the bank (`Exited = 1`) or stay (`Exited = 0`).

**Objectives.**

1. Explore and prepare the data in a reproducible, leakage-free way.
2. Train and compare Logistic Regression, Decision Tree, KNN and SVM under identical conditions.
3. Evaluate the models with metrics suitable for an imbalanced classification problem, not only Accuracy.
4. Select the most suitable model using cross-validation only, and estimate its performance on unseen data.

## 2. Dataset description

- **Source:** Kaggle, *Bank Customer Churn Prediction / Churn Modelling* (<https://www.kaggle.com/kmalit/bank-customer-churn-prediction/data>).
- **Commonly reported size:** about 10,000 customers and 14 columns. The file used has exactly **10,000 rows and 14 columns** (`results/dataset_summary.json`).
- **Columns (as commonly reported):** three identifiers (`RowNumber`, `CustomerId`, `Surname`); ten candidate features (`CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`); and the target `Exited` (1 = left, 0 = stayed).
- **Feature types:** `Geography` and `Gender` are categorical (text). `HasCrCard` and `IsActiveMember` are binary (0/1). The rest are numerical.
- **Schema verification:** the code compares the actual columns with the list above and reports missing and extra columns. Result: the file **matches** the expected schema, with no missing or extra columns.

## 3. Data exploration and preprocessing

**Exploration** (`src/eda.py`, notebook sections 2-5): dataset shape, column types, sample records and descriptive statistics; missing values and duplicate rows; the distribution of the target; histograms of the numerical features split by churn status; churn rates per category of the low-cardinality features; a correlation heatmap; and checks for invalid values (e.g. ages below 18, negative balances, binary columns containing values other than 0/1). Any feature that correlates very strongly with the target (|r| > 0.8) is flagged as possible target leakage.

**Outliers.** Potential outliers are counted with the 1.5 × IQR rule and shown in box plots. They are **not removed**: extreme values such as high ages or large balances describe real customers, and removing them without evidence of an error would bias the model.

**Preprocessing** (`src/preprocessing.py`):

1. Rows with a missing target and exact duplicate rows are removed, so the same record cannot appear in both the training and the test set.
2. The identifier columns `RowNumber`, `CustomerId` and `Surname` are dropped. They identify customers but carry no generalisable information, and `Surname` is personal data.
3. The features (`X`) are separated from the target (`y`).
4. A `ColumnTransformer` applies:
   - to numerical columns: median imputation (a safeguard; it has no effect if no values are missing), followed by standardisation for the scale-sensitive models (Logistic Regression, KNN, SVM and MLP). The Decision Tree receives unscaled values because its splits do not depend on scale;
   - to categorical columns: most-frequent imputation followed by One-Hot Encoding (`handle_unknown="ignore"`).
5. The transformer and the classifier are combined in a scikit-learn `Pipeline`. Every statistic the preprocessing learns (medians, means, standard deviations, categories) is therefore estimated only on the data the pipeline is fitted on: the training folds during cross-validation and the full training set for the final model. This prevents data leakage.

## 4. Algorithms

| Model | Concept | Configuration (scikit-learn) | Why it suits this problem |
|---|---|---|---|
| Logistic Regression | Linear combination of the features, mapped by the sigmoid function to a probability of churn | `LogisticRegression(max_iter=1000)` | Interpretable, fast baseline for binary classification |
| Decision Tree | Hierarchy of if-then splits that maximise class purity | `DecisionTreeClassifier(max_depth=5)` | Captures non-linear rules and interactions; easy to explain |
| K-Nearest Neighbors | Majority vote of the *k* most similar training customers | `KNeighborsClassifier(n_neighbors=15)` | Non-parametric; captures local structure |
| Support Vector Machine | Maximum-margin separating boundary; the RBF kernel allows non-linear boundaries | `SVC(kernel="rbf", C=1.0, gamma="scale")` | Strong on medium-sized tabular data |
| Neural Network (MLP), **additional** | Two hidden layers of neurons trained by back-propagation | `MLPClassifier(hidden_layer_sizes=(32, 16), early_stopping=True, max_iter=500)` | Learns complex non-linear patterns; included as a benchmark |

All models use `random_state=42` where applicable. Hyperparameters are reasonable baselines and were not tuned. Linear Regression, K-Means and K-Medoids, which are also covered in the course, are deliberately not used. Linear Regression predicts continuous values, and K-Means/K-Medoids are unsupervised clustering methods, so their outputs cannot be compared directly with supervised classifiers. The topics used were checked against the course slides (`docs/COURSE_MATERIAL_CHECK.md`).

## 5. Experimental design

1. **Train-test split:** 80% training, 20% test, `stratify=y`, `random_state=42`. The test set is not used again until the final evaluation.
2. **Cross-validation:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set. All models are evaluated on identical folds. Preprocessing is re-fitted inside each fold through the pipeline.
3. **Metrics** (positive class `Exited = 1`): Accuracy, Precision, Recall, F1-score and ROC-AUC. ROC-AUC uses predicted probabilities, or the SVM's decision function. Mean and standard deviation over the five folds are reported, and training-fold scores are recorded to diagnose overfitting.
4. **Model selection rule** (fixed before the experiment): the highest mean cross-validation F1-score among the four main algorithms, with ROC-AUC as the tie-breaker. F1 is chosen because the classes are imbalanced and both missed churners (false negatives) and false alarms (false positives) carry costs.
5. **Final evaluation:** the selected pipeline is re-fitted on the full training set and evaluated **once** on the test set. The test metrics are recomputed by hand from the confusion matrix to verify them.
6. **Additional analyses:** a Decision Tree depth curve (depth 1-20, cross-validated on the training set) to illustrate underfitting and overfitting, and permutation feature importance of the final model on the test set (interpretation only, not used for selection).

## 6. Evaluation metrics

With TP, FP, TN and FN denoting true positives (churners correctly flagged), false positives (loyal customers wrongly flagged), true negatives (loyal customers correctly recognised) and false negatives (churners missed):

- Accuracy = (TP + TN) / (TP + TN + FP + FN)
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 · Precision · Recall / (Precision + Recall)
- ROC-AUC = the area under the curve of True Positive Rate against False Positive Rate over all decision thresholds

Because most customers stay, a trivial classifier that always predicts "stays" achieves high Accuracy but zero Recall. Accuracy is therefore reported but not used for model selection.

## 7. Results

All values below were produced by `python src/train.py` on the real dataset (random seed 42). They are copied from `results/results_summary.md`, and the notebook reproduces them exactly.

### 7.1 Data exploration findings

- The file has **10,000 rows and 14 columns**, and its schema **matches** the commonly reported one exactly (no missing or extra columns).
- **No missing values** and **no duplicate rows**. All suspicious-value checks passed (credit scores within 300-900, ages 18-100, no negative balances or salaries, binary columns contain only 0/1).
- **Target:** 7,963 customers stayed and 2,037 left, a **churn rate of 20.37%** (imbalanced classes).
- 36.2% of customers have a balance of exactly 0. This is plausible, so these rows were kept.
- Potential outliers (1.5 × IQR): **Age 359**, **CreditScore 15**, none in the other continuous columns. They are real customers and were kept.
- Churn rates by group (`results/figures/eda_churn_rate_by_category.png`): Germany 32.4% vs France 16.2% and Spain 16.7%; female 25.1% vs male 16.5%; inactive members 26.9% vs active 14.3%; customers with 2 products 7.6%, with 1 product 27.7%, and with 3 or 4 products 82.7% and 100%. Having a credit card makes almost no difference (20.8% vs 20.2%).
- Split: 8,000 training rows (20.38% churn) and 2,000 test rows (20.35% churn). Stratification kept the churn rate equal.

### 7.2 Cross-validation comparison (training set, 5 folds, mean ± std)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.810 ± 0.007 | 0.597 ± 0.044 | 0.214 ± 0.026 | 0.315 ± 0.033 | 0.763 ± 0.020 |
| **Decision Tree** | 0.853 ± 0.004 | 0.787 ± 0.045 | 0.386 ± 0.049 | **0.514 ± 0.034** | 0.828 ± 0.012 |
| KNN | 0.840 ± 0.009 | 0.741 ± 0.042 | 0.328 ± 0.028 | 0.454 ± 0.035 | 0.819 ± 0.016 |
| SVM | 0.854 ± 0.007 | 0.806 ± 0.018 | 0.375 ± 0.033 | 0.511 ± 0.034 | 0.825 ± 0.014 |
| Neural Network (MLP) *(additional)* | 0.857 ± 0.010 | 0.756 ± 0.042 | 0.438 ± 0.031 | 0.554 ± 0.034 | 0.851 ± 0.014 |

Under the pre-set rule (highest mean CV F1 among the four main algorithms), the **Decision Tree** (`max_depth=5`) was selected.

**Decision Tree depth experiment** (`results/decision_tree_depth_curve.csv`): with depth 1 the tree predicts "stays" for everyone (F1 = 0, underfitting). Validation F1 peaks at **depth 7 (0.553)**. At depth 20, training F1 reaches 0.997 while validation F1 falls to 0.486, a clear case of overfitting.

### 7.3 Selected model on the test set

| Metric | Decision Tree (test set, 2,000 customers) |
|---|---|
| Accuracy | 0.856 |
| Precision | 0.787 |
| Recall | 0.400 |
| F1-score | 0.531 |
| ROC-AUC | 0.842 |

| | Predicted Stayed (0) | Predicted Exited (1) |
|---|---|---|
| **Actually Stayed (0)** | TN = 1549 | FP = 44 |
| **Actually Exited (1)** | FN = 244 | TP = 163 |

The metrics were recalculated by hand from these four counts and match scikit-learn's values. Always predicting "stays" would score an accuracy of 0.796 on the same test set while finding no churners.

**Permutation importance** (drop in test F1 when the feature is shuffled): Age 0.198, NumOfProducts 0.175, Geography 0.060, IsActiveMember 0.056, Balance 0.004. The remaining features had little or no effect.

Figures: `results/figures/test_confusion_matrix.png`, `test_roc_curve.png`, `test_permutation_importance.png`, `cv_model_comparison.png`, `cv_train_vs_validation_f1.png` and `decision_tree_depth_curve.png`.

## 8. Discussion

**Model comparison.** The Decision Tree (CV F1 0.514) and the SVM (0.511) are separated by only 0.003, far less than the fold-to-fold standard deviation of 0.034. They should be regarded as **practically tied**. The tree was preferred by the pre-defined rule, and it is also easier to explain. KNN (0.454) is clearly behind, and Logistic Regression is clearly weakest (F1 0.315, ROC-AUC 0.763). A plausible reason is that churn depends on the features non-linearly. For example, churn is lowest for customers with 2 products and much higher for 1, 3 or 4 products, a pattern a single linear boundary cannot capture. The additional MLP reached the highest CV F1 (0.554) and ROC-AUC (0.851). Under the rule fixed before the experiment it was not eligible for selection, so this is reported as a finding rather than used to change the choice afterwards. That would be a form of selection bias.

**Precision vs Recall.** At the default 0.5 threshold, the selected tree is cautious. When it flags a customer, it is right 78.7% of the time (Precision), but it finds only 40.0% of the real churners (Recall): 163 caught, 244 missed. For a retention campaign, the few false alarms (44) keep the cost of wasted offers low, but most churners would still be lost. If missing a churner costs more than an unnecessary offer, the bank should lower the decision threshold to trade some Precision for higher Recall. The ROC curve (AUC 0.842) shows there is room to do so.

**Accuracy vs baseline.** The test accuracy of 0.856 is only 6 percentage points above the trivial "always stays" baseline (0.796). This confirms that Accuracy alone would greatly overstate the model's usefulness on this imbalanced problem.

**Generalisation.** The test F1 (0.531) is close to the cross-validation estimate (0.514), so the CV procedure gave a reliable estimate and the test set confirms the result. The depth experiment shows that `max_depth=5` is on the safe side: depth 6-7 would score slightly higher, while much deeper trees overfit strongly.

**Important features.** Age and the number of products dominate, followed by Geography and activity status. This matches the exploration findings (older customers, German customers, inactive members and customers with 3-4 products churn more). These are associations, not proof of cause.

## 9. Limitations

- A single dataset of about 10,000 customers from one source and time period. The results may not transfer to other banks, countries or periods.
- Baseline hyperparameters only. Systematic tuning could change the ranking of the models.
- The default 0.5 decision threshold is used, and the class imbalance is not addressed by re-weighting or resampling. Both affect the balance between Precision and Recall.
- The business costs of false positives and false negatives were not quantified, so the selection metric (F1) treats them as equally important.
- Permutation importance measures association, not cause. `Gender` and `Geography` are used as features, and their fairness implications were not analysed.
- The course-material check relied on the English terms in the slides. The Persian explanations should be reviewed manually.

## 10. Conclusion and future work

This project builds a complete, reproducible and leakage-free pipeline for predicting bank customer churn and compares four classical classification algorithms under identical conditions, with a neural network as a benchmark. Models are selected with stratified cross-validation and confirmed once on a held-out test set, using metrics that suit an imbalanced problem. The Decision Tree was selected and generalised as expected (test F1 0.531 vs CV F1 0.514, ROC-AUC 0.842). It ranks customers by churn risk far better than chance, and its high Precision (0.787) means few wasted retention offers. However, at the default threshold it finds only 40% of the churners, so threshold adjustment is the most important practical next step. The SVM performed almost identically, and the additional neural network performed best overall, which makes it a strong candidate for future work.

**Future work:**

- Tune hyperparameters with cross-validated grid search (`GridSearchCV`).
- Adjust the decision threshold, or use class weights, to raise Recall where missing a churner is costly.
- Evaluate ensemble methods such as Random Forest and Gradient Boosting.
- Use a cost-sensitive evaluation based on the actual cost of a retention offer and the value of a retained customer.
- Add a separate, clearly distinguished customer-segmentation analysis with K-Means or K-Medoids (evaluated with Silhouette, cohesion and separation, as taught in the course).
- Analyse model fairness across `Gender` and `Geography`.

## References

1. Kaggle: Bank Customer Churn Prediction / Churn Modelling dataset. <https://www.kaggle.com/kmalit/bank-customer-churn-prediction/data>
2. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825-2830.
3. Course slides: Machine Learning (provided by the course instructor), file `1_30423198638.pdf`.
