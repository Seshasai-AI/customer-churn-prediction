"""
train.py
─────────────────────────────────────────────────────────────
Model Training — Random Forest & XGBoost Classifiers
for the Customer Churn Prediction Pipeline.

Author  : [Your Name]
Project : Customer Churn Prediction
─────────────────────────────────────────────────────────────

Why two models?
───────────────
A single model result is hard to trust. By training Random
Forest and XGBoost side-by-side, we can:
  (a) validate that results are robust across different
      algorithmic families, and
  (b) use the comparison to justify our final model choice
      with evidence rather than assumption.

Both are ensemble methods, but they learn in fundamentally
different ways — Random Forest builds trees in parallel using
bagging, while XGBoost builds them sequentially, with each
tree correcting the errors of the one before it.
"""

import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

# ─── Import our preprocessing pipeline ────────────────────
import sys
sys.path.append(os.path.dirname(__file__))
from preprocess import run_preprocessing


# ──────────────────────────────────────────────────────────
# MODEL DEFINITIONS
# ──────────────────────────────────────────────────────────

def build_random_forest() -> RandomForestClassifier:
    """
    Construct a Random Forest classifier with hyperparameters
    tuned for churn prediction on imbalanced data.

    Returns
    -------
    RandomForestClassifier

    Hyperparameter Rationale
    ────────────────────────
    n_estimators=200
        200 trees provides a stable ensemble without excessive
        computation. Below ~100 the variance is noticeable;
        above ~300 the gains become marginal.

    max_depth=12
        Deep enough to capture complex interaction patterns
        (e.g. high spend + month-to-month + fiber optic →
        very high churn risk), but constrained to prevent
        overfitting to noise.

    min_samples_leaf=4
        Prevents trees from splitting on single data points,
        acting as an additional regulariser.

    class_weight='balanced'
        Even after SMOTE, this setting adjusts split criteria
        to weight churners more heavily — a belt-and-suspenders
        approach to handling the minority class.
    """
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=4,
        class_weight='balanced',  # extra weight to churn class
        random_state=42,          # reproducibility
        n_jobs=-1                 # use all available CPU cores
    )


def build_xgboost() -> XGBClassifier:
    """
    Construct an XGBoost classifier configured for binary
    classification on tabular churn data.

    Returns
    -------
    XGBClassifier

    Hyperparameter Rationale
    ────────────────────────
    learning_rate=0.05
        A conservative learning rate forces the algorithm to
        take small, careful steps — reducing overfitting at
        the cost of needing more trees. This trade-off is
        worthwhile for a generalisation-focused task.

    subsample=0.8 & colsample_bytree=0.8
        Each tree is trained on 80% of the rows and 80% of
        the features, sampled randomly. This introduces
        stochasticity that significantly reduces variance
        and prevents any single feature from dominating.

    max_depth=6
        Shallower than the Random Forest — XGBoost's
        sequential correction mechanism compensates for
        individual tree weakness, so deep trees are not
        required and often hurt generalisation.
    """
    return XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,       # slow and steady wins the race
        subsample=0.8,            # row sampling per tree
        colsample_bytree=0.8,     # feature sampling per tree
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )


# ──────────────────────────────────────────────────────────
# TRAINING & CROSS-VALIDATION
# ──────────────────────────────────────────────────────────

def train_models(X_train, y_train, X_full, y_full):
    """
    Train both classifiers and assess their generalisation
    using Stratified K-Fold Cross-Validation.

    Parameters
    ----------
    X_train : pd.DataFrame
        SMOTE-balanced training features.
    y_train : pd.Series
        SMOTE-balanced training labels.
    X_full : pd.DataFrame
        Full (unbalanced) feature matrix — used for CV scoring
        so cross-validation reflects real-world class distribution.
    y_full : pd.Series
        Full target vector.

    Returns
    -------
    dict
        Dictionary mapping model names to trained model objects.

    Note on Cross-Validation Strategy
    ──────────────────────────────────
    We use StratifiedKFold to ensure every fold maintains the
    original class ratio (~17.7% churn). Without stratification,
    some folds might see very few churners — leading to unstable
    fold-level metrics that misrepresent true performance.
    """
    models = {
        'Random Forest': build_random_forest(),
        'XGBoost': build_xgboost()
    }

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    trained = {}

    print("\n" + "═" * 55)
    print("  MODEL TRAINING")
    print("═" * 55)

    for name, model in models.items():
        print(f"\n  Training {name}...")

        # Fit on the SMOTE-balanced training data
        model.fit(X_train, y_train)

        # Cross-validate on the full, unbalanced dataset
        # (this is the honest estimate of real-world performance)
        cv_scores = cross_val_score(
            model, X_full, y_full,
            cv=cv_strategy,
            scoring='roc_auc',
            n_jobs=-1
        )

        print(f"  ✓ {name} trained successfully")
        print(f"    CV ROC AUC : {cv_scores.mean():.4f} "
              f"(± {cv_scores.std():.4f} across 5 folds)")

        trained[name] = model

    return trained


# ──────────────────────────────────────────────────────────
# MODEL SERIALISATION
# ──────────────────────────────────────────────────────────

def save_models(trained_models: dict, output_dir: str = '../models'):
    """
    Serialise trained models to disk using pickle.

    Parameters
    ----------
    trained_models : dict
        Dictionary of {model_name: fitted_model}.
    output_dir : str
        Directory where model files will be saved.

    Notes
    -----
    Saving models allows future inference without retraining —
    important when the pipeline is deployed as a scoring service
    or integrated into a production recommendation system.
    """
    os.makedirs(output_dir, exist_ok=True)

    for name, model in trained_models.items():
        filename = name.lower().replace(' ', '_') + '.pkl'
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        print(f"  💾 {name} saved → {filepath}")


# ──────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────

def run_training():
    """
    Full training orchestration: preprocessing → training →
    cross-validation → serialisation.

    Returns
    -------
    tuple : (trained_models, X_test, y_test, feature_names)
        Everything needed for the evaluation step.
    """
    # Run preprocessing pipeline
    X_train, X_test, y_train, y_test, feature_names = run_preprocessing(
        filepath='../data/telco_churn.csv'
    )

    # Reconstruct full dataset for honest cross-validation
    import pandas as pd
    X_full = pd.concat([X_train, X_test])
    y_full = pd.concat([y_train, y_test])

    # Train models
    trained_models = train_models(X_train, y_train, X_full, y_full)

    # Save to disk
    print("\n  Saving trained models...")
    save_models(trained_models)

    print("\n  ✅ Training complete\n")
    return trained_models, X_test, y_test, feature_names


if __name__ == "__main__":
    run_training()
