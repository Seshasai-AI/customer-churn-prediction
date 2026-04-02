# 📉 Customer Churn Prediction using Machine Learning

> **Can we predict which customers are about to leave — before they do?**  
> This project answers that question using a full machine learning pipeline built on real-world Telco data patterns.

---

## 🧭 Project Overview

Customer churn — the phenomenon where customers discontinue their relationship with a service provider — is one of the costliest challenges in subscription-based industries. Research consistently shows that **acquiring a new customer costs 5–7× more than retaining an existing one**, making churn prediction a high-value problem for data science teams.

In this project, I built an **end-to-end supervised classification pipeline** that:
- Identifies which customers are at high risk of churning
- Quantifies the key behavioural and contractual drivers of churn
- Delivers actionable, business-interpretable insights for retention strategy

The entire workflow — from raw data ingestion to model evaluation — mirrors the kind of analytical thinking expected in a production data science environment.

---

## 🗂️ Repository Structure

```
customer-churn-prediction/
│
├── data/
│   └── telco_churn.csv          # Raw dataset (7,043 customer records)
│
├── src/
│   ├── preprocess.py            # Data cleaning & feature engineering
│   ├── train.py                 # Model training (RF + XGBoost)
│   └── evaluate.py              # Metrics, plots, and reporting
│
├── notebooks/
│   └── churn_analysis.ipynb     # Full walkthrough — EDA → Modelling → Insights
│
├── reports/
│   └── figures/
│       ├── eda_dashboard.png    # Exploratory analysis visuals
│       ├── model_evaluation.png # ROC, confusion matrix, feature importance
│       └── business_insights.png# Retention strategy analysis
│
├── models/
│   └── (saved model artifacts)  # Serialised RF & XGBoost models
│
├── docs/
│   └── methodology.md           # Detailed technical write-up
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset

| Property | Detail |
|---|---|
| Source | Telco Customer Churn (IBM-style benchmark dataset) |
| Records | 7,043 customers |
| Features | 15 input features (demographic, service, billing) |
| Target | Binary — `Churn: Yes / No` |
| Class Imbalance | ~17.7% churn rate (addressed via SMOTE) |

**Key features used:**
- **Tenure** — How long the customer has been subscribed
- **Contract type** — Month-to-month, One year, Two year
- **Monthly & total charges** — Billing patterns
- **Internet & support services** — Service adoption profile
- **Demographic** — Senior citizen status, partner, dependents

---

## 🔬 Methodology

### 1. Exploratory Data Analysis
Before modelling, I spent significant time understanding the data's structure and asking *why* certain groups churn more. Key questions explored:
- Does tenure protect against churn? *(Yes — strongly)*
- Do higher monthly charges correlate with higher churn? *(Moderately)*
- Which service types are associated with the highest attrition? *(Fiber optic and month-to-month)*

### 2. Feature Engineering
Three engineered features were added beyond the raw columns:

| Feature | Rationale |
|---|---|
| `TenureGroup` | Bucketed tenure into lifecycle stages (0–6m, 7–12m, etc.) |
| `ChargesPerMonth` | Normalises total charges by tenure to detect billing anomalies |
| `HighSpender` | Binary flag for customers paying above the 75th percentile |

### 3. Handling Class Imbalance — SMOTE
With only ~17.7% of customers having churned, a naïve model would simply predict "No Churn" for everyone and achieve 82% accuracy — which is useless in practice. To correct this:

- Applied **SMOTE** (Synthetic Minority Over-sampling Technique) to the training set
- Generated synthetic minority-class samples in feature space
- Resulted in a balanced 50/50 training distribution without duplicating actual data points

### 4. Model Selection
Two ensemble models were trained and compared:

| Model | Why it was chosen |
|---|---|
| **Random Forest** | Strong baseline; interpretable feature importances; robust to overfitting |
| **XGBoost** | State-of-the-art gradient boosting; handles class weights natively; excellent on tabular data |

Both models were evaluated using **Stratified K-Fold Cross-Validation (k=5)** to ensure results generalise beyond the train/test split.

### 5. Evaluation Metrics
Accuracy alone is misleading on imbalanced datasets. The following metrics were prioritised:

- **ROC AUC** — Primary metric; measures the model's ability to rank churners above non-churners
- **Precision-Recall AUC** — Critical for understanding performance on the minority class
- **Confusion Matrix** — Breaks down true/false positives and negatives
- **Classification Report** — Per-class precision, recall, and F1-score

---

## 📈 Results

| Model | Accuracy | ROC AUC | CV AUC (5-fold) |
|---|---|---|---|
| Random Forest | 77.3% | 73.8% | 73.8% |
| **XGBoost** | **80.8%** | **74.0%** | **73.6%** |

🏆 **XGBoost** emerged as the stronger model, achieving 80.8% accuracy and 74.0% ROC AUC on the held-out test set — with consistent performance confirmed through cross-validation.

---

## 💡 Business Insights

The modelling exercise surfaced several concrete, actionable findings for a retention team:

**1. The First Year Is Make or Break**  
Customers in their first 0–12 months show disproportionately high churn rates. This strongly suggests that **onboarding experience and early engagement** are the most critical levers for retention.

**2. Month-to-Month Contracts Are the Biggest Risk Factor**  
Customers on monthly contracts churn at nearly 3× the rate of those on annual or two-year plans. Offering **discounted annual plan upgrades** — particularly in months 2–6 — could meaningfully reduce attrition.

**3. Fiber Optic Users Are Underserved**  
Despite paying premium prices, fiber optic customers exhibit higher churn than DSL users. This points to a potential **service quality or expectation mismatch** that warrants investigation by the product team.

**4. Tech Support Is a Retention Tool**  
Customers who subscribe to tech support churn significantly less. This suggests that **bundling technical support** into standard plans — rather than offering it as an add-on — could improve retention at scale.

**5. Revenue at Risk Is Quantifiable**  
Based on the predicted churners and their monthly charges, a tangible monthly revenue figure is at risk — information that directly informs how much a company should invest in retention programmes.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Visualisation | Matplotlib, Seaborn |
| Environment | Jupyter Notebook |

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python src/train.py

# 4. Or explore interactively
jupyter notebook notebooks/churn_analysis.ipynb
```

---

## 📁 Requirements

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
xgboost>=1.7.0
imbalanced-learn>=0.10.0
matplotlib>=3.6.0
seaborn>=0.12.0
jupyter>=1.0.0
```

---

## 🤝 About This Project

This project was built as a demonstration of applied machine learning on a realistic business problem. Every design decision — from SMOTE over random oversampling, to ROC AUC over accuracy as the primary metric — reflects the kind of considered, defensible reasoning expected in a professional data science context.

If you have feedback, spotted something that could be improved, or want to discuss the methodology, feel free to open an issue or reach out directly.

---

## 📄 License

This project is open-sourced under the [MIT License](LICENSE).

---

*Built with curiosity, validated with data.*
