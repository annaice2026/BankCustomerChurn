# Course-material check

**Source:** `1_30423198638.pdf`, the course slides provided by the teacher. The file is in the project root and is git-ignored so it is not redistributed. It has about 70 pages and is written in Persian.

## How it was checked

No PDF renderer was installed, and the Persian body text uses embedded font encodings that cannot be decoded without a full PDF library. Instead, every page's text stream was read and its **English technical terms and code** were extracted. Each topic below is marked as covered only if its English term appears on a course slide. The Persian explanations around those terms were not read automatically. Before the presentation, open the PDF and skim the listed pages to confirm the details.

## Topics found in the course slides

Page numbers are approximate (the order of the slide's content stream).

| Topic | Evidence in the slides (approx. page) | Used in this project? |
|---|---|---|
| Python tools: pip, NumPy, SciPy, scikit-learn (OpenCV also mentioned) | pp. 2-8, incl. `from sklearn.model_selection import train_test_split` | Yes: NumPy, scikit-learn |
| Data quality (accuracy, completeness, consistency); structured data, CSV | pp. 13-17 | Yes: missing/duplicate/invalid-value checks |
| ML workflow: Data Preparation → Training → Evaluation → Deployment | p. 18 | Yes: overall project structure |
| Supervised, Unsupervised, Reinforcement Learning; labels | p. 19 | Yes: supervised classification |
| Overview: KNN, Neural Networks, Decision Tree, K-Means, K-Medoids, SVM | p. 20 | - |
| Linear Regression | p. 22 | Not as a model (regression, not classification) |
| Logistic Regression, Classification | p. 23 | **Yes, main model** |
| Decision Tree | pp. 25-28 | **Yes, main model** |
| K-Nearest Neighbors (KNN) | pp. 29-32 | **Yes, main model** |
| Support Vector Machine (SVM), hyperplane | pp. 34-39 | **Yes, main model** |
| K-Means | pp. 40-43 | Not used (unsupervised clustering) |
| K-Medoids | pp. 43-45 | Not used (unsupervised clustering) |
| Neural Networks: perceptron, shallow vs deep, softmax, activation functions, loss function, back-propagation, Multilayer Perceptron / Feed-Forward NN | pp. 47-58 | **Yes, additional model** (`MLPClassifier`) |
| K-Fold Cross-Validation | p. 60 | **Yes** (Stratified 5-fold) |
| Train-Test Split | p. 61 | **Yes** (stratified 80/20) |
| Confusion Matrix (TP, FP, FN, TN) | pp. 62-64 | **Yes** |
| Accuracy, Precision, Recall, F1-score | pp. 65-66 | **Yes** |
| ROC curve (TPR, FPR, threshold) and AUC | pp. 67-68 | **Yes** |
| Regression metrics: MAE, MSE, RMSE | p. 70 | Not used (regression metrics) |
| Clustering metrics: Silhouette, Cohesion, Separation | p. 71 | Not used (clustering metrics) |
| Underfitting and Overfitting | pp. 72-73 | **Yes** (train vs validation F1, Decision Tree depth curve) |

## Conclusion

All topics listed in the project brief appear in the course slides. The project uses the supervised classification topics. Linear Regression, K-Means / K-Medoids and the regression and clustering metrics are left out on purpose: they belong to other kinds of problems, and mixing them in would compare incompatible things. A K-Means customer-segmentation extension is listed as possible future work in the report.
