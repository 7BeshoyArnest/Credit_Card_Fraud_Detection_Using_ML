# Credit Card Fraud Detection

Machine learning models that flag fraudulent credit card transactions in a highly imbalanced dataset, with a Flask API and a small desktop GUI for predictions.

## Dataset

- Source: [Kaggle, Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
  
- 284,807 transactions made by European cardholders over two days in September 2013, 492 of them fraud (0.172%).
  
- Features: `V1` to `V28` (PCA components, anonymised), `Time`, `Amount`, and the target `Class` (1 = fraud).
  
- After dropping `Time` and removing duplicate rows, 275,663 transactions remain, 473 of them fraud. Each model uses 29 features (`V1` to `V28` and `Amount`).

## Method

1. Clean the data: drop `Time`, remove duplicates.                                                                                               
2. Split first: 80/20 train/test, stratified, `random_state=42`. The test set has 55,133 rows, 95 of them fraud, and is never resampled.         
3. Scale `Amount` with `StandardScaler`, fitted on the training set only.                                                                        
4. Train Logistic Regression, Decision Tree and Random Forest in three setups, all applied to the training set only:                             
   - no resampling                                                                                                                               
   - random undersampling                                                                                                                         
   - SMOTE oversampling                                                                                                                             
5. Evaluate on the untouched test set with precision, recall, F1 and PR-AUC (average precision). Accuracy is not used because 99.8% of transactions are legitimate.

## Results (fraud class, test set)

| Setup | Model | Precision | Recall | F1 | PR-AUC |

| --- | --- | --- | --- | --- | --- |

| No resampling | Logistic Regression | 0.857 | 0.568 | 0.684 | 0.733 |

| No resampling | Decision Tree | 0.756 | 0.684 | 0.718 | 0.518 |

| No resampling | Random Forest | 0.907 | 0.716 | 0.800 | 0.818 |

| Undersampling | Logistic Regression | 0.035 | 0.926 | 0.068 | 0.561 |

| Undersampling | Decision Tree | 0.018 | 0.895 | 0.035 | 0.016 |

| Undersampling | Random Forest | 0.058 | 0.895 | 0.109 | 0.708 |

| SMOTE | Logistic Regression | 0.057 | 0.895 | 0.107 | 0.692 |

| SMOTE | Decision Tree | 0.387 | 0.737 | 0.507 | 0.285 |

| SMOTE | Random Forest | 0.839 | 0.768 | 0.802 | 0.801 |

Takeaways:

- Random Forest is the strongest model. With no resampling it has the highest precision and PR-AUC (0.907 / 0.818). With SMOTE it has the best F1 (0.802) and higher recall (0.768) at slightly lower precision (0.839).
  
- Undersampling gives high recall but very low precision (many false alarms), so it is not practical on its own.
  
- The saved model is the Random Forest trained on SMOTE-resampled training data.

## Project structure

- `CreditCardFraudDetection.ipynb`: data cleaning, split, resampling, training, evaluation. It saves the model (`Credit_Card_Fraud_Detection_Model`) and the scaler (`scaler`).
  
- `app.py`: Flask API with Swagger docs. It loads the model and scaler, scales `Amount` the same way as in training, then predicts.
  
- `test_api.py`: example request to the API.
  
- The notebook also includes a Tkinter form that takes the 29 feature values and shows the prediction.
  
- `requirements.txt`: dependencies.

## Run it

```bash
pip install -r requirements.txt
```

1. Run the notebook once to create `Credit_Card_Fraud_Detection_Model` and `scaler` in the project folder.
   
2. Start the API:

```bash
python app.py
```

3. Open `http://127.0.0.1:5000/apidocs` for Swagger, or send a POST request to `/predict` with `V1` to `V28` and the raw `Amount`:

```bash
python test_api.py
```

Response: `{"predict": 0, "Description": "The transaction is Legitimate"}` or `{"predict": 1, "Description": "The transaction is Fraudulent"}`.

## Limitations

- The data covers two days of 2013 transactions from one set of cardholders, so results may not carry over to other data.
  
- With only 95 fraud cases in the test set, metrics move noticeably between splits and random seeds.
  
- The features are anonymised PCA components, so predictions are hard to explain.
  
- Not tuned for production use: no threshold tuning, monitoring or cost-sensitive evaluation.
