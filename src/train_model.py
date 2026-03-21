# =========================
# 0) Imports & Settings
# =========================

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.metrics import roc_auc_score, average_precision_score, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier

from src.data_cleaning import clean_data
from src.feature_engineering import add_features

RANDOM_STATE = 99

# =========================
# 1) LOAD + PREPARE DATA
# =========================

df = clean_data("data/churn.xls")
df = add_features(df)

# Drop ID columns
for col in ["acct_ref", "cust_ref"]:
    if col in df.columns:
        df = df.drop(columns=[col])

# Target / Features
y = df["left_flag_num"]
X = df.drop(columns=["left_flag_num", "left_flag"], errors="ignore")

# =========================
# 2) TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=RANDOM_STATE
)

# =========================
# 3) PREPROCESSING
# =========================

num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer([
    ("num", numeric_pipe, num_cols),
    ("cat", categorical_pipe, cat_cols)
])

# =========================
# 4) CROSS VALIDATION SETUP
# =========================

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# =========================
# 5) MODELS
# =========================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss")
}

results = []
trained_models = {}

# =========================
# 6) TRAIN MODELS
# =========================

for name, model in models.items():
    print(f"\n=========================")
    print(f"Training {name}")
    print(f"=========================")

    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("model", model)
    ])

    # Apply GridSearch ONLY to top models
    if name in ["XGBoost", "Gradient Boosting"]:

        if name == "XGBoost":
            param_grid = {
                "model__n_estimators": [100, 200],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05, 0.1]
            }

        elif name == "Gradient Boosting":
            param_grid = {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [3, 5]
            }

        grid = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        best_pipeline = grid.best_estimator_

        print("Best Params:", grid.best_params_)
        print("Best CV Score:", grid.best_score_)

    else:
        pipeline.fit(X_train, y_train)
        best_pipeline = pipeline

    # Evaluate
    probs = best_pipeline.predict_proba(X_test)[:, 1]

    roc = roc_auc_score(y_test, probs)
    pr = average_precision_score(y_test, probs)

    results.append({
        "Model": name,
        "ROC_AUC": roc,
        "PR_AUC": pr
    })

    trained_models[name] = best_pipeline

# =========================
# 7) MODEL COMPARISON
# =========================

df_results = pd.DataFrame(results)
df_results = df_results.sort_values(by="ROC_AUC", ascending=False)

print("\n=========================")
print("MODEL COMPARISON RESULTS")
print("=========================")
print(df_results)

os.makedirs("outputs", exist_ok=True)
df_results.to_csv("outputs/model_comparison.csv", index=False)

# =========================
# 8) BEST MODEL
# =========================

best_model_name = df_results.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print(f"\n🔥 BEST MODEL: {best_model_name}")

# =========================
# 9) FINAL EVALUATION
# =========================

probs = best_model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)

print("\nFINAL PERFORMANCE")
print("------------------")
print("ROC AUC:", roc_auc_score(y_test, probs))
print(classification_report(y_test, preds))

# =========================
# 10) SAVE MODEL
# =========================

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/churn_model.pkl")
joblib.dump(X_test, "models/X_test.pkl")
joblib.dump(y_test, "models/y_test.pkl")

print("\nModel saved successfully")