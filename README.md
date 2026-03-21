# 📊 Customer Churn Intelligence Engine

An end-to-end machine learning system designed to predict customer churn, explain key drivers, and generate actionable business strategies.

---

## 🚀 Project Overview

This project builds a **production-style churn intelligence system** that goes beyond prediction by integrating:

* Predictive modeling
* Threshold optimization
* Explainability (SHAP)
* Customer segmentation
* Business recommendations
* Interactive deployment (Streamlit)

---

## 🔄 End-to-End Pipeline

```
Raw Data
   ↓
Data Cleaning
   ↓
Feature Engineering
   ↓
Model Training (XGBoost / Gradient Boosting)
   ↓
Evaluation (ROC, PR, Metrics)
   ↓
Threshold Optimization
   ↓
Explainability (SHAP)
   ↓
Customer Segmentation
   ↓
Business Recommendations
   ↓
Streamlit App
```

---

## 📊 Model Performance

### ROC Curve

![ROC Curve](outputs/figures/roc_curve.png)

### Precision-Recall Curve

![PR Curve](outputs/figures/pr_curve.png)

---

## 🤖 Model Comparison

![Model Comparison](outputs/figures/model_comparison_combined.png)

👉 Multiple models were evaluated and compared using ROC-AUC and PR-AUC.

---

## 🎯 Threshold Optimization

* Evaluated thresholds: **0.35 vs 0.40**
* Balanced recall vs precision for business needs

👉 Lower threshold → catch more churners
👉 Higher threshold → reduce false alarms

---

## 🧠 Model Explainability (SHAP)

![SHAP Summary](outputs/figures/shap_summary.png)

👉 Identifies key drivers influencing churn predictions.

---

## 🧩 Customer Segmentation

Segments created using **quantile-based thresholds**:

* 💸 Bill-Shock Risk
* 🆕 New & Under-Adopted
* 🌟 High-Value
* ⚠️ Service Issue
* 🧱 Stable Core

---

## 📊 Churn Drivers by Segment

![Churn Drivers](outputs/figures/churn_drivers_by_segment.png)

👉 Shows how behavior differs across segments.

---

## 📉 Add-On Adoption Insight

![Add-on Adoption](outputs/figures/churn_vs_addon_adoption.png)

👉 Customers with more add-ons show lower churn rates.

---

## 💡 Business Recommendations

| Segment         | Strategy                         |
| --------------- | -------------------------------- |
| Bill-Shock Risk | Offer billing review / discounts |
| New Customers   | Improve onboarding               |
| High-Value      | Loyalty rewards                  |
| Service Issues  | Improve support                  |
| Stable Core     | Upsell & monitor                 |

---

## 🌐 Streamlit Application

Interactive app that:

* Accepts customer inputs
* Predicts churn probability
* Assigns segment
* Recommends actions

### ▶️ Run locally:

```
streamlit run app/app.py
```

---

## 🏗️ Project Structure

```
customer-churn-intelligence/
│
├── app/
├── src/
├── models/
├── outputs/
│   └── figures/
├── requirements.txt
└── README.md
```

---

## 🛠️ Installation

```
pip install -r requirements.txt
```

---

## 📌 Key Skills Demonstrated

* Machine Learning Engineering
* Feature Engineering
* Model Evaluation & Optimization
* Explainable AI (SHAP)
* Data Visualization
* Business Analytics
* End-to-End Deployment

---

## 💬 Summary

This project transforms raw data into a **decision intelligence system** that predicts churn, explains why it happens, and recommends actions.

---

## 👤 Author

**Olalekan Ogunsola**
Data Engineer | Analytics Engineer | Machine Learning

---

## ⭐ If you found this useful, please give it a star!
