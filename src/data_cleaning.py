import pandas as pd
import numpy as np

def clean_data(data):

    # =========================
    # 🔥 HANDLE BOTH INPUT TYPES
    # =========================
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        if str(data).endswith(".csv"):
            df = pd.read_csv(data)
        else:
            df = pd.read_excel(data)

    # =========================
    # 1) STANDARDIZE TEXT
    # =========================
    obj_cols = df.select_dtypes(include="object").columns
    for c in obj_cols:
        df[c] = df[c].astype(str).str.strip()

    df.replace({"": np.nan, "None": np.nan, "nan": np.nan, "NaN": np.nan}, inplace=True)

    # =========================
    # 2) TARGET
    # =========================
    if "left_flag" in df.columns:
        df["left_flag_num"] = df["left_flag"].map({"Yes": 1, "No": 0})

    # =========================
    # 3) NUMERIC FIXES
    # =========================
    numeric_cols = [
        "tenure_mo","age_years","monthly_fee","total_billed","avg_gb_download",
        "refunds_total","extra_data_fees_total","long_dist_fees_total","avg_long_dist_fee",
        "dependents_count","referrals_count"
    ]

    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # =========================
    # 4) CLIPPING
    # =========================
    for c in ["monthly_fee","total_billed","refunds_total","avg_long_dist_fee","long_dist_fees_total"]:
        if c in df.columns:
            df[c] = df[c].clip(lower=0)

    if "tenure_mo" in df.columns:
        df["tenure_mo"] = df["tenure_mo"].clip(lower=0)

    # =========================
    # 5) MISSING VALUES
    # =========================
    if "recent_offer" in df.columns:
        df["recent_offer"] = df["recent_offer"].fillna("Unknown")

    if "internet_tech" in df.columns:
        df["internet_tech"] = df["internet_tech"].fillna("Unknown")

    if "total_billed" in df.columns:
        df["total_billed"] = df["total_billed"].fillna(df["total_billed"].median())

    # =========================
    # 6) DROP CONSTANT
    # =========================
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=constant_cols)

    return df