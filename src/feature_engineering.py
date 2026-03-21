import pandas as pd
import numpy as np

def add_features(df):
    df = df.copy()

    # Tenure group + early lifecycle flag
    if "tenure_mo" in df.columns:
        bins = [0, 6, 12, 24, 36, 48, 60, 72, np.inf]
        labels = ["0–6", "7–12", "13–24", "25–36", "37–48", "49–60", "61–72", "73+"]
        df["tenure_group"] = pd.cut(df["tenure_mo"], bins=bins, labels=labels, include_lowest=True)
        df["early_lifecycle_flag"] = (df["tenure_mo"] <= 12).astype(int)

    # Age group
    if "age_years" in df.columns:
        age_bins = [0, 25, 35, 45, 55, 65, np.inf]
        age_labels = ["0–25", "26–35", "36–45", "46–55", "56–65", "66+"]
        df["age_group"] = pd.cut(df["age_years"], bins=age_bins, labels=age_labels, include_lowest=True)

    # Service bundle count
    service_cols = [
        "add_on_security", "add_on_backup", "add_on_protection", "tech_support_std",
        "premium_support", "stream_tv", "stream_movies", "stream_music", "unlimited_data_opt"
    ]
    service_cols = [c for c in service_cols if c in df.columns]

    def yes_no_to01(x):
        if pd.isna(x):
            return 0
        x = str(x).strip().lower()
        return 1 if x in ["yes", "y", "true", "1"] else 0

    if service_cols:
        for c in service_cols:
            df[c + "_01"] = df[c].apply(yes_no_to01)
        df["services_addon_count"] = df[[c + "_01" for c in service_cols]].sum(axis=1)

    # Billing intensity
    if "total_billed" in df.columns and "tenure_mo" in df.columns:
        df["avg_billed_per_month"] = df["total_billed"] / df["tenure_mo"].replace(0, 1)

    # Friction flags
    if "extra_data_fees_total" in df.columns:
        df["data_fee_friction_flag"] = (df["extra_data_fees_total"].fillna(0) > 0).astype(int)

    if "refunds_total" in df.columns:
        df["refund_flag"] = (df["refunds_total"].fillna(0) > 0).astype(int)

    # Referral flag
    if "referrals_count" in df.columns:
        df["referral_flag"] = (df["referrals_count"].fillna(0) > 0).astype(int)

    # Usage flag
    if "avg_gb_download" in df.columns:
        cutoff = df["avg_gb_download"].median()
        df["high_usage_flag"] = (df["avg_gb_download"] > cutoff).astype(int)

    return df