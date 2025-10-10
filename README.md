💳 Credit Card Fraud Detection
This project uses machine learning to detect fraudulent credit card transactions. The dataset is highly imbalanced, and the model is designed to identify rare fraud cases with high precision and recall.

📌 Overview
Credit card fraud is a significant issue worldwide. Detecting fraudulent transactions early can help financial institutions and customers avoid severe losses. This project focuses on:

Building classification models to detect fraud

Handling class imbalance effectively

Evaluating models using appropriate metrics

📊 Dataset
Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud                                                                                   
Transactions: 284,807

Fraudulent: 492 (0.172%)

Features: 30 total, all numerical (PCA transformed), including:

Time, Amount, Class (target: 1 for fraud, 0 for normal)

The dataset contains transactions made by credit cards in September 2013 by European cardholders.
This dataset presents transactions that occurred in two days, where we have 492 frauds out of 284,807 transactions. The dataset is highly unbalanced, the positive class (frauds) account for 0.172% of all transactions.

It contains only numerical input variables which are the result of a PCA transformation. Unfortunately, due to confidentiality issues, we cannot provide the original features and more background information about the data. Features V1, V2, … V28 are the principal components obtained with PCA, the only features which have not been transformed with PCA are 'Time' and 'Amount'. Feature 'Time' contains the seconds elapsed between each transaction and the first transaction in the dataset. The feature 'Amount' is the transaction Amount, this feature can be used for example-dependant cost-sensitive learning. Feature 'Class' is the response variable and it takes value 1 in case of fraud and 0 otherwise.

Given the class imbalance ratio, we recommend measuring the accuracy using the Area Under the Precision-Recall Curve (AUPRC). Confusion matrix accuracy is not meaningful for unbalanced classification.

🛠️ Technologies Used
Python

pandas, numpy

matplotlib, seaborn

scikit-learn

imbalanced-learn (for SMOTE)

🔍 Exploratory Data Analysis (EDA)
Analyzed class imbalance

Visualized distributions of Amount and Time

Correlation heatmaps and box plots for insights

⚙️ Preprocessing
Feature scaling using StandardScaler

Synthetic Minority Oversampling (SMOTE) to balance classes

Train-test split (typically 80/20)

🤖 Models Used
Logistic Regression

Decision Tree

Random Forest

XGBoost

Support Vector Machines (SVM)

📈 Evaluation Metrics
Due to class imbalance, we focus on:

Confusion Matrix

Precision, Recall, F1-score

ROC-AUC Score

PR AUC (Precision-Recall Curve)


📌 Key Results

| Model               | Precision | Recall   | F1-score | ROC-AUC |
| ------------------- | --------- | -------- | -------- | ------- |
| Logistic Regression | ✅ High    | ✅ High   | ✅ High   | ✅ Good  |
| XGBoost             | ✅ Higher  | ✅ Higher | ✅ Better | ✅ Best  |


XGBoost delivered the best results on fraud detection with balanced metrics.
