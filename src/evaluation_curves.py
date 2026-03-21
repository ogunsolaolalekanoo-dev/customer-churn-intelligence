import os
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score

# =========================
# 1) LOAD MODEL + DATA
# =========================

model = joblib.load("models/churn_model.pkl")
X_test = joblib.load("models/X_test.pkl")
y_test = joblib.load("models/y_test.pkl")

os.makedirs("outputs/figures", exist_ok=True)

# =========================
# 2) PREDICT PROBABILITIES
# =========================

probs = model.predict_proba(X_test)[:, 1]

# =========================
# 3) ROC CURVE
# =========================

fpr, tpr, thresholds = roc_curve(y_test, probs)
roc_auc = roc_auc_score(y_test, probs)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.3f})")

# diagonal line
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve")
plt.legend()

plt.savefig("outputs/figures/roc_curve.png", dpi=300, bbox_inches="tight")
plt.close()

print("ROC AUC:", roc_auc)
print("ROC curve saved.")

# =========================
# 4) PRECISION-RECALL CURVE (VERY IMPORTANT)
# =========================

precision, recall, thresholds_pr = precision_recall_curve(y_test, probs)
pr_auc = average_precision_score(y_test, probs)

plt.figure(figsize=(6,5))
plt.plot(recall, precision, label=f"PR Curve (AUC = {pr_auc:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()

plt.savefig("outputs/figures/pr_curve.png", dpi=300, bbox_inches="tight")
plt.close()

print("PR AUC:", pr_auc)
print("PR curve saved.")