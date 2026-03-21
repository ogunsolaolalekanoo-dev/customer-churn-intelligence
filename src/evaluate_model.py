import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# =========================
# 1) LOAD MODEL + DATA
# =========================

model = joblib.load("models/churn_model.pkl")
X_test = joblib.load("models/X_test.pkl")
y_test = joblib.load("models/y_test.pkl")

# =========================
# 2) PREDICT
# =========================

probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)

# =========================
# 3) METRICS
# =========================

accuracy = accuracy_score(y_test, preds)
precision = precision_score(y_test, preds)
recall = recall_score(y_test, preds)
f1 = f1_score(y_test, preds)
roc_auc = roc_auc_score(y_test, probs)

print("\nMODEL PERFORMANCE ON TEST SET")
print("----------------------------------")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC AUC   : {roc_auc:.4f}")

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, preds))

# =========================
# 4) CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_test, preds)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("outputs/figures/confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nConfusion matrix saved.")