import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import shap

# =========================
# 1) LOAD MODEL + DATA
# =========================

model_pipeline = joblib.load("models/churn_model.pkl")
X_test = joblib.load("models/X_test.pkl")

# Create output folder
os.makedirs("outputs/figures", exist_ok=True)

# =========================
# 2) EXTRACT MODEL + PREPROCESSOR
# =========================

preprocessor = model_pipeline.named_steps["preprocess"]
model = model_pipeline.named_steps["model"]

# Transform data
X_test_transformed = preprocessor.transform(X_test)

# Get feature names
feature_names = preprocessor.get_feature_names_out()

# =========================
# 3) FEATURE IMPORTANCE
# =========================

print("\nFEATURE IMPORTANCE")

if hasattr(model, "feature_importances_"):
    importances = model.feature_importances_

    df_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    print(df_importance.head(20))

    # Plot
    plt.figure(figsize=(8,6))
    top_features = df_importance.head(15)

    plt.barh(top_features["feature"], top_features["importance"])
    plt.gca().invert_yaxis()
    plt.title("Top 15 Feature Importances")

    plt.savefig("outputs/figures/feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Save table
    df_importance.to_csv("outputs/feature_importance.csv", index=False)

# =========================
# 4) SHAP EXPLAINABILITY
# =========================

print("\nRUNNING SHAP...")

# Convert sparse to dense if needed
if not isinstance(X_test_transformed, np.ndarray):
    X_test_transformed = X_test_transformed.toarray()

# Use small sample (faster)
sample_size = min(500, X_test_transformed.shape[0])
X_sample = X_test_transformed[:sample_size]

explainer = shap.Explainer(model)
shap_values = explainer(X_sample)

# =========================
# 5) SHAP SUMMARY PLOT
# =========================

plt.figure()
shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)

plt.savefig("outputs/figures/shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()

print("SHAP summary plot saved.")

# =========================
# 6) SHAP BAR PLOT
# =========================

plt.figure()
shap.plots.bar(shap_values, show=False)

plt.savefig("outputs/figures/shap_bar.png", dpi=300, bbox_inches="tight")
plt.close()

print("SHAP bar plot saved.")