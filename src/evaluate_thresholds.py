import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =========================
# 1) LOAD MODEL + DATA
# =========================

model = joblib.load("models/churn_model.pkl")
X_test = joblib.load("models/X_test.pkl")
y_test = joblib.load("models/y_test.pkl")

# =========================
# 2) GET PROBABILITIES
# =========================

probs = model.predict_proba(X_test)[:, 1]

# =========================
# 3) THRESHOLDS TO TEST
# =========================

thresholds = [0.35, 0.40]

results = []

for t in thresholds:

    preds = (probs >= t).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    results.append({
        "threshold": t,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    })

df_results = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print(df_results)

# Save
df_results.to_csv("outputs/threshold_comparison.csv", index=False)