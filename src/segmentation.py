# =========================
# 0) IMPORTS
# =========================

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_cleaning import clean_data
from src.feature_engineering import add_features

# Create folders
os.makedirs("outputs", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)

# =========================
# 1) LOAD DATA + MODEL
# =========================

model = joblib.load("models/churn_model.pkl")

df = clean_data("data/churn.xls")
df = add_features(df)

# Drop IDs
for col in ["acct_ref", "cust_ref"]:
    if col in df.columns:
        df = df.drop(columns=[col])

print("\nDATA LOADED:", df.shape)

# =========================
# 2) 🔥 CLEAN CATEGORICAL COLUMNS (GLOBAL FIX)
# =========================

cat_cols = df.select_dtypes(include="object").columns

for col in cat_cols:
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

print("\nCATEGORICAL CLEANING DONE")

# =========================
# 3) PREDICT CHURN PROBABILITY
# =========================

X = df.drop(columns=["left_flag_num", "left_flag"], errors="ignore")
df["churn_probability"] = model.predict_proba(X)[:, 1]

THRESHOLD = 0.40
df["churn_risk"] = (df["churn_probability"] >= THRESHOLD).astype(int)

# =========================
# 4) QUANTILE ANALYSIS (DATA-DRIVEN)
# =========================

features = [
    "tenure_mo",
    "monthly_fee",
    "avg_billed_per_month",
    "extra_data_fees_total",
    "refunds_total",
    "services_addon_count",
    "referrals_count"
]

quantiles = df[features].quantile([0.25, 0.5, 0.75, 0.9]).T
quantiles.columns = ["p25", "p50", "p75", "p90"]

quantiles.to_csv("outputs/feature_quantiles.csv")

print("\nFEATURE QUANTILES")
print(quantiles.round(2))

# =========================
# 5) DEFINE CUT-OFFS
# =========================

bill_shock_cutoff = df["extra_data_fees_total"].quantile(0.75)
new_cutoff = 12
low_addon_cutoff = 1
high_value_cutoff = 4

# =========================
# 6) SEGMENTATION
# =========================

df["segment"] = "Stable Core"

# 🔥 Bill Shock
df.loc[
    df["extra_data_fees_total"] > bill_shock_cutoff,
    "segment"
] = "Bill-Shock Risk"

# 🔥 New & Under-Adopted
df.loc[
    (df["extra_data_fees_total"] <= bill_shock_cutoff) &
    (df["tenure_mo"] <= new_cutoff) &
    (df["services_addon_count"] <= low_addon_cutoff),
    "segment"
] = "New & Under-Adopted"

# 🔥 High Value
df.loc[
    df["services_addon_count"] >= high_value_cutoff,
    "segment"
] = "High-Value"

# 🔥 Service Issue
df.loc[
    df["refunds_total"] > 0,
    "segment"
] = "Service Issue"

# =========================
# 7) BUSINESS ACTIONS
# =========================

def recommend_action(segment):
    if segment == "Bill-Shock Risk":
        return "Offer billing review or discount"

    elif segment == "New & Under-Adopted":
        return "Provide onboarding and engagement"

    elif segment == "High-Value":
        return "Offer loyalty rewards and premium support"

    elif segment == "Service Issue":
        return "Fix service and proactive outreach"

    else:
        return "Monitor and upsell"

df["recommended_action"] = df["segment"].apply(recommend_action)

# =========================
# 8) SAVE SEGMENT DATA
# =========================

df.to_csv("outputs/customer_segments.csv", index=False)

print("\nSEGMENT DISTRIBUTION")
print(df["segment"].value_counts())

# =========================
# 9) 🔥 FIXED DRIVER FEATURES (ROBUST)
# =========================

# Fiber optic (FIXED)
df["fiber_optic_flag"] = (
    df["internet_tech"]
    .astype(str)
    .str.contains("fiber", case=False, na=False)
).astype(int) if "internet_tech" in df.columns else 0

# Month-to-month
df["month_to_month_flag"] = (
    df["contract_term"]
    .astype(str)
    .str.contains("month", case=False, na=False)
).astype(int) if "contract_term" in df.columns else 0

# No tech support
df["no_tech_support_flag"] = (
    df["tech_support_std"]
    .astype(str)
    .str.contains("no", case=False, na=False)
).astype(int) if "tech_support_std" in df.columns else 0

# No security
df["no_security_flag"] = (
    df["add_on_security"]
    .astype(str)
    .str.contains("no", case=False, na=False)
).astype(int) if "add_on_security" in df.columns else 0

# Debug check
print("\nFIBER OPTIC DISTRIBUTION:")
print(df["fiber_optic_flag"].value_counts(normalize=True))

# =========================
# 10) SEGMENT DRIVER ANALYSIS
# =========================

seg_df = df.groupby("segment").agg({
    "fiber_optic_flag": "mean",
    "month_to_month_flag": "mean",
    "no_tech_support_flag": "mean",
    "no_security_flag": "mean"
}).reset_index()

seg_df.columns = [
    "segment",
    "fiber_optic_share",
    "month_to_month_share",
    "no_tech_support_share",
    "no_security_share"
]

# Melt
plot_df = seg_df.melt(
    id_vars="segment",
    var_name="driver",
    value_name="share"
)

plot_df["pct"] = plot_df["share"] * 100

pretty_names = {
    "fiber_optic_share": "Fiber optic",
    "month_to_month_share": "Month-to-month",
    "no_tech_support_share": "No tech support",
    "no_security_share": "No security add-on"
}

plot_df["driver"] = plot_df["driver"].map(pretty_names)

# Plot
plt.figure(figsize=(11,6))

ax = sns.barplot(
    data=plot_df,
    x="driver",
    y="pct",
    hue="segment"
)

plt.title("Key Churn Driver Shares by Segment")
plt.ylabel("Share of Customers (%)")
plt.xlabel("")
plt.xticks(rotation=20)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", padding=2, fontsize=9)

plt.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.tight_layout()

plt.savefig(
    "outputs/figures/churn_drivers_by_segment.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =========================
# 11) FINAL MESSAGE
# =========================

print("\nSEGMENTATION + DRIVER ANALYSIS COMPLETE")