# Technical Methodology

## Customer Churn Prediction — Design Decisions & Rationale

This document provides a more detailed account of the analytical and engineering decisions made throughout this project, intended for readers with a data science or machine learning background.

---

## 1. Problem Framing

Customer churn prediction is framed as a **binary supervised classification** task:

- **Target variable**: `Churn` (Yes = 1, No = 0)
- **Positive class**: Churned customers (minority, ~17.7%)
- **Evaluation priority**: Maximise recall on the positive class while maintaining acceptable precision

The business cost asymmetry matters here. Missing a churner (false negative) is typically more costly than incorrectly flagging a loyal customer (false positive), because the latter can still be engaged through low-cost retention offers, while the former results in permanent revenue loss.

---

## 2. Class Imbalance — Why SMOTE Over Alternatives

The dataset has a 5.7:1 class ratio (retained:churned). Several strategies were considered:

| Strategy | Pros | Cons | Decision |
|---|---|---|---|
| Do nothing | Simple | Model predicts majority class; churners effectively ignored | ❌ Rejected |
| Random oversampling | Easy to implement | Exact duplicates → overfitting risk | ❌ Rejected |
| **SMOTE** | Synthetic samples in feature space; reduces overfitting vs. duplication | Assumes linear interpolation between neighbours is meaningful | ✅ **Chosen** |
| Class weights | No data generation required | Less effective when imbalance is severe | Used as supplement in RF |
| Undersampling | Balanced classes | Discards real data; loses information | ❌ Rejected |

SMOTE was applied **exclusively to the training set**. Applying it before splitting would introduce data leakage — synthetic test samples derived from training data would inflate test-set performance metrics artificially.

---

## 3. Feature Engineering Rationale

### TenureGroup
Tenure as a continuous variable assumes a smooth, linear relationship with churn probability. In practice, customer behaviour is stage-dependent: a customer in month 3 faces different switching costs, value perceptions, and engagement levels than a customer in month 36. Lifecycle bucketing allows the model to learn stage-specific patterns.

### ChargesPerMonth
`TotalCharges` is confounded by tenure — a 5-year customer will accumulate large totals regardless of their monthly rate. Dividing by tenure (+1) produces a tenure-normalised billing rate that separates "high spender" from "long tenure" signals.

### HighSpender
A binary flag above the 75th percentile of MonthlyCharges. Premium customers may have fundamentally different churn motivations (value-for-money perception, competitor offers) compared to budget customers (service quality, price sensitivity). This flag gives the model an explicit signal to learn segment-specific patterns.

---

## 4. Model Selection — Random Forest vs XGBoost

Both models are ensemble methods, but they differ fundamentally in their learning mechanism:

**Random Forest (Bagging)**
- Builds `n` trees independently and in parallel
- Each tree sees a bootstrap sample of rows and a random subset of features
- Final prediction is a majority vote / probability average
- Strong baseline; naturally resistant to overfitting; feature importances are stable

**XGBoost (Gradient Boosting)**
- Builds trees sequentially; each tree corrects the residual errors of the previous ensemble
- Uses second-order gradient information (Newton's method) for leaf weight optimisation
- Generally achieves higher accuracy on tabular data at the cost of more hyperparameter sensitivity
- Handles missing values natively; supports monotone constraints

Both models were included to validate that results are robust across algorithmic families, not artefacts of a single model's inductive biases.

---

## 5. Evaluation Metric Justification

**Why ROC AUC over accuracy?**

A classifier that predicts "No Churn" for all customers achieves ~82% accuracy on this dataset. This is a meaningless result for a churn prediction system. ROC AUC measures the probability that a randomly selected churner receives a higher predicted probability than a randomly selected non-churner — an accuracy-independent measure of ranking ability.

**Why Precision-Recall AUC additionally?**

ROC AUC can be overly optimistic on imbalanced datasets because it includes true negatives (the majority class) in its calculation. Precision-Recall AUC focuses exclusively on the model's performance on the positive (minority) class, providing a more critical assessment of real-world utility.

**Confusion matrix interpretation**

In a retention context:
- **True Positives** (churner correctly identified) → can be offered a retention incentive
- **False Negatives** (churner missed) → highest business cost; lost revenue with no intervention opportunity
- **False Positives** (loyal customer flagged as churner) → minor cost; unnecessary retention offer
- **True Negatives** (loyal customer correctly classified) → no action needed

This asymmetry suggests optimising the model's decision threshold toward higher recall, accepting lower precision, depending on the cost structure of the retention programme.

---

## 6. Cross-Validation Strategy

Stratified K-Fold (k=5) was used over simple train/test evaluation because:

1. A single train/test split has high variance — a particularly "easy" or "hard" split can produce misleading results
2. Cross-validation provides confidence intervals around performance estimates
3. Stratification ensures every fold sees the same ~17.7% churn rate, preventing folds with too few minority-class examples

The CV scores reported are mean ROC AUC across 5 folds, with standard deviation available to assess consistency.

---

## 7. Limitations & Future Work

| Limitation | Potential Improvement |
|---|---|
| Synthetic dataset | Validate on real operator data with temporal splits |
| Label encoding for categoricals | OneHotEncoder or target encoding for high-cardinality features |
| No hyperparameter search | Bayesian optimisation (Optuna) for systematic tuning |
| Static threshold (0.5) | Threshold optimisation based on business cost function |
| No temporal validation | Time-based train/test split to simulate real deployment |
| Single feature importance method | SHAP values for instance-level explainability |

---

*This methodology document is intended to accompany the code and visualisations in this repository.*
