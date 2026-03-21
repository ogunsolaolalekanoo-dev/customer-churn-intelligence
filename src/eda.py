import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_cleaning import clean_data
from src.feature_engineering import add_features

# =========================
# 1) LOAD DATA
# =========================

df = clean_data("data/churn.xls")
df = add_features(df)

# Create output folder
os.makedirs("outputs/figures", exist_ok=True)

print("\nDATA SHAPE:", df.shape)

# =========================
# 2) TARGET DISTRIBUTION
# =========================

print("\nTARGET DISTRIBUTION")
print(df["left_flag_num"].value_counts(normalize=True))

plt.figure()
sns.countplot(x="left_flag_num", data=df)
plt.title("Churn Distribution")
plt.savefig("outputs/figures/churn_distribution.png")
plt.close()

# =========================
# 3) CHURN BY TENURE GROUP
# =========================

print("\nCHURN BY TENURE GROUP")
print(pd.crosstab(df["tenure_group"], df["left_flag_num"], normalize="index"))

plt.figure(figsize=(8,5))
sns.barplot(x="tenure_group", y="left_flag_num", data=df)
plt.title("Churn Rate by Tenure Group")
plt.xticks(rotation=45)
plt.savefig("outputs/figures/churn_by_tenure.png")
plt.close()

# =========================
# 4) CHURN BY AGE GROUP
# =========================

if "age_group" in df.columns:
    print("\nCHURN BY AGE GROUP")
    print(pd.crosstab(df["age_group"], df["left_flag_num"], normalize="index"))

    plt.figure(figsize=(8,5))
    sns.barplot(x="age_group", y="left_flag_num", data=df)
    plt.title("Churn Rate by Age Group")
    plt.xticks(rotation=45)
    plt.savefig("outputs/figures/churn_by_age.png")
    plt.close()

# =========================
# 5) CHURN BY CONTRACT TERM
# =========================

if "contract_term" in df.columns:
    print("\nCHURN BY CONTRACT TERM")
    print(pd.crosstab(df["contract_term"], df["left_flag_num"], normalize="index"))

    plt.figure(figsize=(6,4))
    sns.barplot(x="contract_term", y="left_flag_num", data=df)
    plt.title("Churn by Contract Term")
    plt.savefig("outputs/figures/churn_by_contract.png")
    plt.close()

# =========================
# 6) CHURN BY INTERNET TECH
# =========================

if "internet_tech" in df.columns:
    print("\nCHURN BY INTERNET TECH")
    print(pd.crosstab(df["internet_tech"], df["left_flag_num"], normalize="index"))

    plt.figure(figsize=(6,4))
    sns.barplot(x="internet_tech", y="left_flag_num", data=df)
    plt.title("Churn by Internet Technology")
    plt.savefig("outputs/figures/churn_by_internet.png")
    plt.close()

# =========================
# 7) CHURN BY PAYMENT METHOD
# =========================

if "payment_method" in df.columns:
    print("\nCHURN BY PAYMENT METHOD")
    print(pd.crosstab(df["payment_method"], df["left_flag_num"], normalize="index"))

    plt.figure(figsize=(8,5))
    sns.barplot(x="payment_method", y="left_flag_num", data=df)
    plt.title("Churn by Payment Method")
    plt.xticks(rotation=45)
    plt.savefig("outputs/figures/churn_by_payment.png")
    plt.close()

# =========================
# 8) ENGINEERED FEATURES ANALYSIS
# =========================

features = [
    "services_addon_count",
    "early_lifecycle_flag",
    "refund_flag",
    "data_fee_friction_flag",
    "high_usage_flag"
]

for col in features:
    if col in df.columns:
        print(f"\nCHURN BY {col.upper()}")
        print(pd.crosstab(df[col], df["left_flag_num"], normalize="index"))

        plt.figure()
        sns.barplot(x=col, y="left_flag_num", data=df)
        plt.title(f"Churn by {col}")
        plt.savefig(f"outputs/figures/churn_by_{col}.png")
        plt.close()

# =========================
# 9) NUMERIC DISTRIBUTIONS
# =========================

numeric_cols = ["monthly_fee", "tenure_mo", "total_billed"]

for col in numeric_cols:
    if col in df.columns:
        plt.figure()
        sns.histplot(df[col], kde=True)
        plt.title(f"{col} Distribution")
        plt.savefig(f"outputs/figures/{col}_distribution.png")
        plt.close()

print("\nEDA COMPLETE — figures saved in outputs/figures/")


import numpy as np

print("\nCUSTOM EDA: AGE + DEPENDENTS")

df_plot = df.copy()

if "has_dependents" in df_plot.columns:
    df_plot["has_dependents"] = df_plot["has_dependents"].fillna("Unknown")

if "age_years" in df_plot.columns:
    bins = [0, 25, 35, 45, 55, 65, 120]
    labels = ["0–25", "26–35", "36–45", "46–55", "56–65", "66+"]
    df_plot["age_group"] = pd.cut(df_plot["age_years"], bins=bins, labels=labels, include_lowest=True)

    rates = (
        df_plot.groupby(["age_group", "has_dependents"])["left_flag"]
        .apply(lambda s: (s == "Yes").mean())
        .reset_index(name="churn_rate")
    )

    wide = rates.pivot(index="age_group", columns="has_dependents", values="churn_rate").fillna(0)

    x = np.arange(len(wide.index))
    bar_width = 0.8 / len(wide.columns)

    plt.figure(figsize=(10,5))

    for i, col in enumerate(wide.columns):
        plt.bar(x + i*bar_width, wide[col].values, width=bar_width, label=str(col))

    plt.xticks(x + bar_width*(len(wide.columns)-1)/2, wide.index.astype(str))
    plt.ylim(0, 1)
    plt.xlabel("Age Group")
    plt.ylabel("Churn Rate")
    plt.title("Customer Churn Rate by Age Group and Dependents Status")

    plt.legend(title="Has Dependents", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.savefig("outputs/figures/churn_age_dependents.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\nAge vs Dependents Table:")
    print(wide.round(3))

    print("\nCUSTOM EDA: CONTRACT + INTERNET TECH")

if "contract_term" in df.columns and "internet_tech" in df.columns:

    pivot = df.pivot_table(
        index="contract_term",
        columns="internet_tech",
        values="left_flag_num",
        aggfunc="mean"
    ).sort_index()

    fig, ax = plt.subplots(figsize=(10,4))
    pivot.plot(kind="bar", ax=ax)

    # Centered title with CHURN in red
    y = 1.08
    fontsize = 14

    t1 = ax.text(0, y, "Customer ", fontsize=fontsize, transform=ax.transAxes)
    t2 = ax.text(0, y, "CHURN ", fontsize=fontsize, color="darkred",
                 fontweight="bold", transform=ax.transAxes)
    t3 = ax.text(0, y, "Rate by Contract Term and Internet Technology",
                 fontsize=fontsize, transform=ax.transAxes)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    w1 = t1.get_window_extent(renderer).width
    w2 = t2.get_window_extent(renderer).width
    w3 = t3.get_window_extent(renderer).width
    total_width = w1 + w2 + w3

    center_x = ax.transAxes.transform((0.5, 0))[0]
    start_x = center_x - total_width / 2

    inv = ax.transAxes.inverted()
    x1 = inv.transform((start_x, 0))[0]
    x2 = inv.transform((start_x + w1, 0))[0]
    x3 = inv.transform((start_x + w1 + w2, 0))[0]

    t1.set_position((x1, y))
    t2.set_position((x2, y))
    t3.set_position((x3, y))

    ax.set_ylabel("Churn rate")
    ax.set_xlabel("Contract term")
    ax.set_ylim(0, 1)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    ax.legend(title="Internet tech", bbox_to_anchor=(1.02, 1), loc="upper left")

    print("\nChurn rate summary (proportions):")
    print(pivot.round(3))

    print("\nChurn rate summary (percentages):")
    print((pivot * 100).round(1))

    plt.savefig("outputs/figures/churn_contract_internet.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\nMODEL COMPARISON VISUALIZATION (ROC AUC + PR AUC)")

try:
    df_models = pd.read_csv("outputs/model_comparison.csv")

    # Sort by ROC AUC
    df_models = df_models.sort_values(by="ROC_AUC", ascending=False)

    import numpy as np

    x = np.arange(len(df_models))
    width = 0.35

    plt.figure(figsize=(10,5))

    # Bars
    plt.bar(x - width/2, df_models["ROC_AUC"], width, label="ROC AUC")
    plt.bar(x + width/2, df_models["PR_AUC"], width, label="PR AUC")

    # Labels
    plt.xticks(x, df_models["Model"])
    plt.ylabel("Score")
    plt.xlabel("Model")
    plt.title("Model Comparison (ROC AUC vs PR AUC)")
    plt.ylim(0, 1)

    # Add values on bars
    for i in range(len(df_models)):
        plt.text(x[i] - width/2, df_models["ROC_AUC"].iloc[i] + 0.01,
                 f"{df_models['ROC_AUC'].iloc[i]:.3f}", ha='center')

        plt.text(x[i] + width/2, df_models["PR_AUC"].iloc[i] + 0.01,
                 f"{df_models['PR_AUC'].iloc[i]:.3f}", ha='center')

    plt.legend()

    plt.savefig("outputs/figures/model_comparison_combined.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Combined model comparison chart saved.")

except FileNotFoundError:
    print("Run train_model.py first to generate model_comparison.csv")

    print("\nCUSTOM EDA: ADD-ON ADOPTION VS CHURN")

if "services_addon_count" in df.columns:

    addon_churn = (
        df.groupby("services_addon_count")["left_flag_num"]
          .mean()
          .reset_index()
    )

    plt.figure(figsize=(9,6))

    sns.barplot(
        data=addon_churn,
        x="services_addon_count",
        y="left_flag_num"
    )

    plt.title("Embedded: Churn Declines with Add-On Adoption")
    plt.xlabel("Number of Add-Ons")
    plt.ylabel("Churn Rate")

    plt.tight_layout()

    # Save as PNG (clean name)
    plt.savefig(
        "outputs/figures/churn_vs_addon_adoption.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(addon_churn.round(3))