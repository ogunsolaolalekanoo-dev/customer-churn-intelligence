import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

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
# 3) TEST MULTIPLE THRESHOLDS
# =========================

thresholds = np.arange(0.2, 0.8, 0.05)

results = []

for t in thresholds:
    preds = (probs >= t).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    accuracy = accuracy_score(y_test, preds)

    # 🔥 NEW: Specificity
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    results.append({
        "threshold": t,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy,
        "f1_score": f1,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    })

df_results = pd.DataFrame(results)

# =========================
# 4) SORT RESULTS
# =========================

df_results = df_results.sort_values(by="recall", ascending=False)

print("\nTHRESHOLD RESULTS")
print(df_results)

# Save results
df_results.to_csv("outputs/threshold_results.csv", index=False)

# =========================
# 5) VISUALIZATION
# =========================

plt.figure(figsize=(10,5))

plt.plot(df_results["threshold"], df_results["precision"], label="Precision")
plt.plot(df_results["threshold"], df_results["recall"], label="Recall")
plt.plot(df_results["threshold"], df_results["specificity"], label="Specificity")
plt.plot(df_results["threshold"], df_results["accuracy"], label="Accuracy")
plt.plot(df_results["threshold"], df_results["f1_score"], label="F1 Score")

plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Threshold Tuning: Precision vs Recall vs Specificity vs Accuracy")
plt.legend()

plt.savefig("outputs/figures/threshold_curve.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nThreshold curve saved.")