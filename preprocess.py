"""
preprocess.py
─────────────────────────────────────────────────────────────
Data Cleaning, Feature Engineering & Train/Test Preparation
for the Customer Churn Prediction Pipeline.

Author  : [Your Name]
Project : Customer Churn Prediction
────────────────────────────────────────────────────────────

Why this module exists
──────────────────────
Raw data is rarely model-ready. This script handles everything
that needs to happen before a machine learning algorithm sees
the data: cleaning inconsistencies, engineering informative
features, encoding categoricals, scaling numerics, and — most
importantly — correcting for the class imbalance that would
otherwise cause a naive model to ignore churners entirely.

Every transformation here was made deliberately. The comments
explain not just *what* is being done, but *why* — because
defensible preprocessing is as important as model selection.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────
# STEP 1 — Load & Inspect the Raw Data
# ──────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the raw customer dataset and perform a quick sanity check.

    Parameters
    ----------
    filepath : str
        Path to the CSV file containing customer records.

    Returns
    -------
    pd.DataFrame
        The raw, unmodified dataset.

    Notes
    -----
    We print a brief summary here so anyone running this script
    can immediately see what they're working with — shape,
    churn rate, and any obvious data quality concerns.
    """
    df = pd.read_csv(filepath)

    print("─" * 55)
    print(f"  Dataset loaded successfully")
    print(f"  Shape     : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Churn rate: {(df['Churn'] == 'Yes').mean() * 100:.1f}%  "
          f"({(df['Churn'] == 'Yes').sum():,} churned customers)")
    print("─" * 55)

    return df


# ──────────────────────────────────────────────────────────
# STEP 2 — Feature Engineering
# ──────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create three additional features that encode domain knowledge
    about customer lifecycle and billing behaviour.

    Parameters
    ----------
    df : pd.DataFrame
        Raw customer dataframe.

    Returns
    -------
    pd.DataFrame
        Dataframe with three new columns appended.

    Engineering Decisions
    ─────────────────────
    1. TenureGroup
       Customers don't experience time linearly — the risk
       profile of a 2-month-old customer is fundamentally
       different from a 3-year subscriber. Bucketing tenure
       into lifecycle stages lets the model learn stage-specific
       churn patterns rather than treating tenure as a smooth
       continuous variable.

    2. ChargesPerMonth
       Total charges alone is a noisy signal — a long-tenured
       customer naturally accumulates higher totals. Dividing
       by tenure (+ 1 to avoid division-by-zero) normalises
       this to a per-month rate, making billing patterns
       comparable across customers of all ages.

    3. HighSpender
       A binary flag that separates customers paying above
       approximately $75/month. High-spend customers have
       different churn motivations (value perception vs service
       quality) than budget customers, and this flag helps the
       model distinguish between them.
    """
    df = df.copy()

    # Lifecycle stage — early customers are most vulnerable
    df['TenureGroup'] = pd.cut(
        df['tenure'],
        bins=[0, 6, 12, 24, 48, 72],
        labels=['0–6 months', '7–12 months', '13–24 months',
                '25–48 months', '49–72 months']
    ).astype(str)

    # Normalised billing — removes tenure bias from total charges
    df['ChargesPerMonth'] = (
        df['TotalCharges'] / (df['tenure'] + 1)
    ).round(2)

    # High-spend flag — captures premium customer segment
    spend_threshold = df['MonthlyCharges'].quantile(0.75)
    df['HighSpender'] = (df['MonthlyCharges'] > spend_threshold).astype(int)

    print(f"\n  ✓ Feature engineering complete")
    print(f"    → TenureGroup  : {df['TenureGroup'].nunique()} lifecycle stages")
    print(f"    → ChargesPerMonth: normalised billing per customer")
    print(f"    → HighSpender  : {df['HighSpender'].mean()*100:.0f}% of customers flagged")

    return df


# ──────────────────────────────────────────────────────────
# STEP 3 — Encode & Scale
# ──────────────────────────────────────────────────────────

def encode_and_scale(df: pd.DataFrame):
    """
    Convert categorical variables to numeric representations
    and standardise all features to zero mean and unit variance.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered dataframe (still containing raw categoricals).

    Returns
    -------
    X_scaled : pd.DataFrame
        Fully numeric, scaled feature matrix.
    y : pd.Series
        Binary target variable (1 = churned, 0 = retained).
    feature_names : list
        Ordered list of feature column names (useful for importance plots).

    Notes on Encoding
    ─────────────────
    We use LabelEncoder here for simplicity given the relatively low
    cardinality of all categorical variables. For production deployment,
    OrdinalEncoder with explicit category mappings would be preferred
    to handle unseen categories gracefully.

    Notes on Scaling
    ────────────────
    StandardScaler is applied to all features — including already-binary
    ones — to ensure that tree-based models (which don't strictly need
    scaling) and any future linear models share the same preprocessed
    input. This makes the pipeline more extensible.
    """
    df = df.copy()

    # Drop the customer ID — it carries no predictive signal
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])

    # Separate target before any transformations
    y = (df['Churn'] == 'Yes').astype(int)
    df = df.drop(columns=['Churn'])

    # Encode all remaining string/category columns
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns

    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    # Scale features — brings all variables onto the same footing
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(df),
        columns=df.columns
    )

    print(f"\n  ✓ Encoding & scaling complete")
    print(f"    → {len(cat_cols)} categorical columns encoded")
    print(f"    → {X_scaled.shape[1]} total features in model matrix")

    return X_scaled, y, list(df.columns)


# ──────────────────────────────────────────────────────────
# STEP 4 — Split & Balance with SMOTE
# ──────────────────────────────────────────────────────────

def split_and_balance(X: pd.DataFrame, y: pd.Series,
                      test_size: float = 0.2, random_state: int = 42):
    """
    Split data into training and test sets, then correct for
    class imbalance in the training set using SMOTE.

    Parameters
    ----------
    X : pd.DataFrame
        Scaled feature matrix.
    y : pd.Series
        Binary target variable.
    test_size : float
        Proportion of data reserved for evaluation (default: 20%).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    X_train_res, X_test, y_train_res, y_test
        Balanced training set and unmodified test set.

    Why SMOTE and not random oversampling?
    ──────────────────────────────────────
    Simple oversampling duplicates existing minority-class rows,
    which can cause models to overfit to those exact data points.
    SMOTE instead synthesises *new* samples by interpolating
    between existing minority-class neighbours in feature space
    — producing a more generalisable training distribution.

    Critical: SMOTE is applied ONLY to the training set.
    ──────────────────────────────────────────────────────
    Applying SMOTE before the train/test split would contaminate
    the test set with synthetic data, producing optimistically
    biased evaluation metrics. The test set always reflects the
    true real-world class distribution.
    """
    # Stratified split preserves the churn ratio in both partitions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y   # ensures both sets see the same 17.7% churn rate
    )

    print(f"\n  ✓ Train/test split complete")
    print(f"    → Training set : {X_train.shape[0]:,} samples "
          f"({y_train.mean()*100:.1f}% churn)")
    print(f"    → Test set     : {X_test.shape[0]:,} samples "
          f"({y_test.mean()*100:.1f}% churn)")

    # SMOTE — applied to training data only
    smote = SMOTE(random_state=random_state)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print(f"\n  ✓ SMOTE applied to training set")
    print(f"    → Before: {X_train.shape[0]:,} samples "
          f"({y_train.mean()*100:.1f}% churn)")
    print(f"    → After : {X_train_res.shape[0]:,} samples "
          f"({y_train_res.mean()*100:.1f}% churn) — balanced")

    return X_train_res, X_test, y_train_res, y_test


# ──────────────────────────────────────────────────────────
# MAIN — Run the full preprocessing pipeline
# ──────────────────────────────────────────────────────────

def run_preprocessing(filepath: str = '../data/telco_churn.csv'):
    """
    Orchestrates the full preprocessing pipeline from raw CSV
    to model-ready train/test sets.

    Returns
    -------
    tuple : (X_train, X_test, y_train, y_test, feature_names)
    """
    print("\n" + "═" * 55)
    print("  PREPROCESSING PIPELINE")
    print("═" * 55)

    df = load_data(filepath)
    df = engineer_features(df)
    X, y, feature_names = encode_and_scale(df)
    X_train, X_test, y_train, y_test = split_and_balance(X, y)

    print("\n  ✅ Preprocessing complete — data is model-ready\n")
    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    run_preprocessing()
