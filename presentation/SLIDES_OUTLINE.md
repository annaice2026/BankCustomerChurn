# Presentation outline (text version)

This is the slide-by-slide content of `Bank_Customer_Churn_Presentation.pptx`. The `.pptx` file is **generated** by:

```bash
python presentation/build_presentation.py
```

The script reads every number and chart from `results/`. If a result file is missing, the slide shows a yellow **PLACEHOLDER** box and the script prints a warning. To replace the placeholders with real results, run `python src/eda.py` and `python src/train.py`, then run the script again.

> **Status:** the `.pptx` has been generated from the real experiment results. It contains no placeholders. Items marked *[from results]* are read from `results/` each time the script runs.

---

**Slide 1: Title**
- Bank Customer Churn Prediction
- Using and Comparing Machine-Learning Algorithms
- University Machine-Learning Course Project
- Presented by: **Anna Elahi**

**Slide 2: Introduction and Business Problem**
- Churn = a customer leaves the bank. Keeping customers is cheaper than winning new ones.
- Banks already hold customer data (demographics, products, balance, activity).
- Question: can we predict in advance who is likely to leave?
- Flow diagram: Predict → Target → Retain

**Slide 3: Project Objective and Classification Task**
- Diagram: Customer features → ML classifier → Exited? (1 = leaves, 0 = stays)
- Binary supervised classification; positive class `Exited = 1`
- Compare Logistic Regression, Decision Tree, KNN, SVM (+ MLP as an additional model)
- Select with cross-validation, confirm once on the test set

**Slide 4: Dataset Overview and Target Variable**
- Stat cards: rows, columns, churn rate, missing values *[from results]*
- Feature table (CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Exited)
- Chart: target distribution *[from results]*
- Schema check note *[from results]*

**Slide 5: Data Exploration and Preprocessing**
- 6 steps: explore → keep real outliers → drop identifiers → one-hot encode → scale → Pipeline (no leakage)
- Chart: churn rate by category *[from results]*
- Duplicates, missing values and outlier counts *[from results]*

**Slide 6: Algorithms Compared**
- Cards: Logistic Regression, Decision Tree, KNN, SVM, Neural Network (MLP, additional)
- Note: Linear Regression and K-Means/K-Medoids were taught but solve different problem types

**Slide 7: Experimental Design**
- Diagram: dataset → 80% training / 20% test (locked) *[row counts from results]*
- Diagram: Stratified 5-fold CV grid
- stratify=y, random_state=42, same folds for all models, preprocessing inside the Pipeline, selection by mean CV F1

**Slide 8: Evaluation Metrics**
- 2×2 confusion-matrix diagram: TN, FP, FN, TP with business meaning
- Formulas: Accuracy, Precision, Recall, F1, ROC-AUC
- Precision/Recall trade-off for retention campaigns

**Slide 9: Model Comparison Results**
- Table: mean ± std of each CV metric per model; the selected model is highlighted *[from results]*
- Selected model and the reason *[from results]*
- Test-set metric cards *[from results]*

**Slide 10: Confusion Matrix and Interpretation**
- Confusion-matrix chart *[from results]*
- TP/FN/FP/TN with actual counts, Recall and Precision in words, the always-"stays" baseline *[from results]*

**Slide 11: Discussion, Limitations and Conclusion**
- Discussion: best model, CV vs test consistency, train vs validation gap, Decision Tree overfitting, top features *[from results]*
- Limitations: one dataset, no tuning, default threshold, association ≠ causation, costs not quantified
- Conclusion and future work: tuning, threshold/class weights, ensembles, cost-based evaluation

**Slide 12: Thank you / Questions**

**Slide 13: Appendix (backup)**
- Decision Tree depth curve (underfitting vs overfitting) *[from results]*
- Full cross-validation comparison chart *[from results]*

Each slide has speaker notes in the `.pptx` (View → Notes).

## Persian version

`python presentation/build_presentation_fa.py` creates `Bank_Customer_Churn_Presentation_FA.pptx`. It has the same 13 slides plus a backup slide 14, with Persian text, a mirrored right-to-left layout, Persian digits and Persian speaker notes. The charts are Persian versions (titles, labels, digits) drawn by `src/charts_fa.py` into `results/figures_fa/`. Technical terms (Accuracy, Precision, Recall, F1, ROC-AUC, TP/FP/TN/FN, Pipeline) stay in English, as in the course slides. The title slide shows both آنا الهی and Anna Elahi.

**Slide 14 (Persian deck only) - Appendix: all models on the test set (for learning).** A table of every model's cross-validation F1 and test-set Accuracy, Precision, Recall, F1 and ROC-AUC, from `python src/train.py --model all`, with the official model highlighted. The text points out that the best model on the test set differs from the best in cross-validation, and that this is why the official model is chosen by cross-validation only.

`python presentation/build_presentation_fa.py --model <key>` (keys: logistic, tree, knn, svm, mlp) builds a separate exploration deck, `Bank_Customer_Churn_Presentation_FA_<key>.pptx`, whose slides 9-11 show that model. The title slide and slides 9-11 carry an amber "exploration version - not the official selection" label, and the official deck is not changed.
