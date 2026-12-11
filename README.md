# Financial Fraud Detection (XGBoost)

End-to-end machine learning pipeline for detecting fraudulent transactions on the imbalanced **PaySim** dataset (6.36M transactions, ~0.13% fraud rate).

## Pipeline Overview
* **Feature Engineering:** Extracted cyclical time features (`hour`, `day_of_week`) from `step`; dropped high-cardinality IDs (`nameOrig`, `nameDest`) and rule-based leakage (`isFlaggedFraud`).
* **Preprocessing:** Built a leakage-free `sklearn.pipeline.Pipeline` with `ColumnTransformer` (`OneHotEncoder` for transaction `type`, `StandardScaler` for numerical features).
* **Model & Tuning:** Trained a GPU-accelerated `XGBClassifier` with `scale_pos_weight` to handle class imbalance, tuned via `GridSearchCV` (3-fold CV) optimizing `PR-AUC` (`average_precision`).
* **Threshold Optimization:** Tuned the decision threshold on the Precision-Recall curve (`Precision >= 0.80`) to maximize the `F1-score`.

## Test Set Results (1,272,524 transactions)

| Metric | Default Threshold (`0.50`) | Tuned Threshold |
| :--- | :---: | :---: |
| **PR-AUC** | `0.959` | **`0.959`** |
| **F1-score (Fraud)** | `0.535` | **`0.902`** |
| **Precision (Fraud)** | — | **`0.950`** |
| **Recall (Fraud)** | — | **`0.861`** |

* **True Positives (Caught Fraud):** `1,395` / `1,620`
* **False Positives (False Alarms):** `78` / `1,270,904` (`0.006%`)
* **False Negatives (Missed Fraud):** `225`

<img width="500" height="400" alt="image (6)" src="https://github.com/user-attachments/assets/1e9cd1ff-2068-4db3-86f0-ac0199c92e80" />


## Usage

```python
import joblib

artifact = joblib.load('fraud_detection_pipeline.joblib')
model = artifact['best_model']
threshold = artifact['best_threshold']

proba = model.predict_proba(X_new)[:, 1]
predictions = (proba >= threshold).astype(int)
```

## Tech Stack
`Python` • `Pandas` • `NumPy` • `Scikit-learn` • `XGBoost` • `Matplotlib` • `Joblib`
