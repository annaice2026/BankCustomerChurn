# Master Prompt for Claude Code
## Build the Bank Customer Churn Prediction Project, Its Learning Guide, and Presentation

Act as a senior Python machine-learning engineer, an academic project mentor, and a technical presentation designer. I need you to complete the following university machine-learning project from start to finish.

**Presenter / Student name: Anna Elahi**

Your task is to create the complete project implementation, a beginner-friendly step-by-step guide explaining how to run and understand it, and a polished PowerPoint presentation for the university project. These are three deliverables that you must create inside the project repository. Do not stop after writing a plan: inspect the available files, implement the project, run it where possible, and generate the deliverables.

---

## 1. Project topic

**Project title:** Bank Customer Churn Prediction Using and Comparing Machine-Learning Algorithms

**Business problem:** Predict whether a bank customer is likely to leave the bank.

**Machine-learning task:** Binary supervised classification.

**Target column:** `Exited`
- `1` means the customer left the bank.
- `0` means the customer stayed.

**Dataset:** Kaggle — Churn Modelling / Bank Customer Churn Prediction  
https://www.kaggle.com/kmalit/bank-customer-churn-prediction/data

The commonly used dataset contains approximately 10,000 rows and columns such as `RowNumber`, `CustomerId`, `Surname`, `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`, and `Exited`.

Do not assume the actual dataset has exactly this schema. Inspect the real CSV file and document any differences.

If the dataset is not already available:
1. Create a `dataset/` directory.
2. Explain clearly how I can download the CSV manually from Kaggle and where I must place it.
3. Do not bypass Kaggle authentication or silently replace the dataset with a different one.
4. If you use an officially accessible alternative download location, verify that it is the same dataset and document the source.

---

## 2. Inspect the course material before implementation

Look through the repository for the machine-learning course PDF or other course notes. The course PDF may be in the project root or a folder such as `course_material/`.

Read the relevant sections and use the course material as the authority for deciding which algorithms and evaluation methods were taught. If you cannot find the PDF, tell me clearly and proceed using the topics listed below, while marking the course-material verification as pending.

The course topics are expected to include some or all of the following:
- Linear Regression and Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- K-Means and K-Medoids
- Neural Networks
- Train-Test Split
- K-Fold Cross-Validation
- Confusion Matrix
- Accuracy, Precision, Recall, F1-score
- ROC curve and AUC
- Regression metrics: MAE, MSE and RMSE
- Clustering metrics: Silhouette, Cohesion and Separation
- Underfitting and Overfitting

Do not claim that a topic was taught unless you have verified it in the course PDF.

---

## 3. Algorithms to implement and compare

Implement the following supervised classification algorithms using Python and scikit-learn:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Support Vector Machine (SVM)

If the course PDF covers neural networks and it is practical to implement one reliably, add a simple `MLPClassifier` as an additional model. Clearly identify it as an additional model.

Use reasonable baseline hyperparameters. Explain each algorithm in beginner-friendly language and explain why it is suitable for this classification problem.

Important methodological distinction:
- Linear Regression is primarily a regression algorithm for predicting continuous values. Do not use it as a primary model for this binary classification task.
- K-Means and K-Medoids are unsupervised clustering algorithms. Do not compare their results directly with supervised classification models. You may include an optional, clearly separated customer-segmentation extension if it is useful and covered by the course.
- Do not use regression metrics such as MAE, MSE or RMSE as the main metrics for the churn classifiers.

---

## 4. Data exploration and preprocessing

Build a clear and reproducible data-preparation workflow.

It must:
- Load the CSV file.
- Display the dataset shape, column names, data types, sample records and descriptive statistics.
- Check missing values and duplicate rows.
- Inspect the distribution of the target column `Exited`.
- Plot the target distribution and useful feature distributions.
- Identify suspicious or invalid values.
- Remove identifier or non-predictive columns such as `RowNumber`, `CustomerId`, and `Surname`, if they exist. Explain why.
- Separate features (`X`) from the target (`y`).
- Encode categorical columns such as `Geography` and `Gender` using One-Hot Encoding.
- Scale numerical features for algorithms that are sensitive to feature scale, especially Logistic Regression, KNN and SVM.
- Use `Pipeline` and `ColumnTransformer` from scikit-learn so preprocessing is fitted only on training data and cross-validation folds. Avoid data leakage.
- Inspect potential outliers, but do not automatically remove legitimate extreme values without justification.
- Use stratification when splitting the data because the churn and non-churn classes may be imbalanced.

Include simple explanations of every preprocessing step.

---

## 5. Model training and evaluation

Use a consistent experimental design for all models:

1. Split the dataset into training and test sets, preferably 80% training and 20% testing.
2. Use `stratify=y` and a fixed random seed for reproducibility.
3. Run Stratified 5-Fold Cross-Validation on the training data.
4. Compare models using the same training data and equivalent preprocessing.
5. Select the most suitable model based on the cross-validation results and the project objective.
6. Evaluate the selected model on the untouched test set. Do not use the test set for model selection.

Report these classification metrics:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC, where the model provides suitable probability or decision scores

Treat `Exited = 1` as the positive class.

Explain the meaning of:
- True Positive (TP)
- False Positive (FP)
- True Negative (TN)
- False Negative (FN)

Explain the business trade-off between Recall and Precision. For example, a bank may want to identify as many actual churners as possible, but too many false alarms may waste retention resources.

Because the target may be imbalanced, do not rely on Accuracy alone.

Generate a model-comparison table and useful charts. All metrics, charts and conclusions must be produced from the actual dataset and actual model execution. Never invent or hardcode results. If the dataset is unavailable or the experiment cannot run, use clearly marked placeholders and explain what is needed to complete the experiment.

---

## 6. Required project implementation

Create a clean, understandable repository structure. You may improve this structure if needed, but keep it beginner-friendly.

Suggested structure:

```text
bank-customer-churn/
├── dataset/
│   └── README.md
├── notebooks/
│   └── bank_churn_analysis.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
├── results/
│   └── generated metrics and charts
├── docs/
│   └── STEP_BY_STEP_GUIDE.md
├── report/
│   └── project_report.md
├── presentation/
│   └── Bank_Customer_Churn_Presentation.pptx
├── requirements.txt
├── README.md
└── .gitignore
```

The Jupyter Notebook should be the main learning walkthrough. Reusable logic may be placed in the `src/` folder.

Use Python, pandas, NumPy, matplotlib, seaborn and scikit-learn where appropriate. Avoid unnecessary complexity and additional frameworks.

---

## 7. Deliverable A — Complete working project

Create all code, notebooks, configuration and supporting files needed to run the project.

Requirements:
- The notebook must run from top to bottom.
- Use clear variable names and beginner-friendly comments.
- Use paths relative to the project root.
- Make the random seed explicit.
- Save generated charts and metrics under `results/`.
- Save the final trained model if appropriate.
- Include a `requirements.txt`.
- Include a `README.md` with prerequisites, installation, dataset instructions, execution commands and output locations.
- Do not include private credentials or personal data in the repository.
- Do not commit the dataset if its licence or file size makes that unsuitable.

---

## 8. Deliverable B — Step-by-step learning and execution guide

Create a detailed guide at:

`docs/STEP_BY_STEP_GUIDE.md`

Write this guide in clear, simple English suitable for a beginner who is new to machine learning. Explain both how to run the project and what each stage means.

The guide must include:

1. What the project does and what problem it solves.
2. What the dataset contains and what `Exited` means.
3. Required software and Python version.
4. How to create and activate a Python virtual environment on Windows and macOS/Linux.
5. How to install dependencies.
6. How to download and place the Kaggle dataset.
7. How to open and run the Jupyter Notebook.
8. How to run any Python scripts from the terminal.
9. What each preprocessing step does and why it is necessary.
10. How each algorithm works at a conceptual beginner level.
11. What Train-Test Split and Stratified K-Fold Cross-Validation mean.
12. How to interpret Accuracy, Precision, Recall, F1-score, ROC-AUC and the Confusion Matrix.
13. How to find and understand generated results and charts.
14. Common errors and troubleshooting, including missing packages, missing CSV files, incorrect working directories and notebook-kernel problems.
15. A suggested checklist for preparing and rehearsing the university presentation.

Include exact terminal commands that match the actual files you create. Do not write commands for files or scripts that do not exist.

Also create `report/project_report.md` as an academic-style project report containing:
- Abstract
- Introduction and problem statement
- Dataset description
- Data exploration and preprocessing
- Algorithms and their conceptual explanations
- Experimental design
- Results
- Discussion
- Limitations
- Conclusion and future work

Populate the Results section only with real results from an executed experiment. Otherwise, clearly mark it as pending.

---

## 9. Deliverable C — PowerPoint presentation

Create a polished, university-ready PowerPoint file at:

`presentation/Bank_Customer_Churn_Presentation.pptx`

**Presenter name on the title slide: Anna Elahi**

The presentation should be written in clear, professional English and use a consistent modern design. Keep slides readable and avoid overcrowding them with text.

Create approximately 10–12 slides covering:
1. Title slide — project title and presenter name Anna Elahi
2. Introduction and business problem
3. Project objective and classification task
4. Dataset overview and target variable
5. Data exploration and preprocessing
6. Algorithms used and short explanations
7. Experimental design: Train-Test Split and Cross-Validation
8. Evaluation metrics
9. Actual model comparison results
10. Confusion Matrix and interpretation
11. Discussion, limitations and conclusion
12. Thank you / Questions

Use diagrams, charts and tables where they improve understanding. Reuse actual charts generated by the project where possible.

Critical presentation rules:
- Do not invent model scores or experimental findings.
- If the experiment has not run, put clearly labelled placeholders on result slides and explain in the guide how to replace them.
- Once the experiment has run, insert the actual generated metrics and charts.
- Ensure the name `Anna Elahi` is spelled exactly this way on the title slide.
- Use a professional academic tone suitable for a student presenting to an instructor and classmates.

If PowerPoint-generation dependencies are missing, install or use an appropriate available Python library if permitted. If you cannot generate a `.pptx`, create a complete slide-by-slide Markdown alternative and explain why the PowerPoint could not be generated.

---

## 10. Verification and quality assurance

Before declaring the work complete:

- Inspect the actual dataset schema.
- Run the project end-to-end if the dataset is available.
- Verify that all imports and scripts work.
- Verify that the notebook runs from beginning to end.
- Verify that all models use consistent splits and preprocessing.
- Verify that cross-validation does not leak information from validation folds.
- Verify that generated metrics match the actual predictions.
- Verify that the presentation contains the actual results, or clearly labelled placeholders if execution was not possible.
- Verify that the guide's commands match the repository.
- Check spelling, formatting and file paths.
- Do not claim that a test passed unless you actually ran it.

If any step cannot be completed, state exactly what prevented it and provide the precise manual action I need to take.

---

## 11. How to work with me

I am a beginner in machine learning, so prioritize clarity and learning over clever or overly complicated code.

Work in stages:
1. Inspect the repository and course PDF.
2. Summarize the implementation plan and any missing inputs.
3. Build the project.
4. Run and verify it.
5. Create the learning guide and academic report.
6. Create the PowerPoint presentation.
7. Review all deliverables for consistency.

You may proceed with reasonable defaults. Ask me a question only if an essential input is missing and cannot be handled safely with a documented assumption. Do not make destructive changes to existing files without asking first.

At the end, provide a concise completion summary containing:
- The files and folders you created.
- Exact commands to install and run the project.
- Whether the dataset was available.
- Whether the experiment was actually executed successfully.
- The location of the real results and generated charts.
- The location of the learning guide and PowerPoint presentation.
- Any remaining manual steps.

**Final instruction: Deliver all three requested outputs — the working machine-learning project, the step-by-step learning guide, and the PowerPoint presentation — not merely a written plan.**
