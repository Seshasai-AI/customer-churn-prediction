"""
main.py
─────────────────────────────────────────────────────────────
Entry Point — Customer Churn Prediction Pipeline

Author  : [Your Name]
Project : Customer Churn Prediction
─────────────────────────────────────────────────────────────

Run this file to execute the full pipeline end-to-end:
  preprocessing → training → evaluation → visualisation

Usage
─────
    python main.py

Outputs
───────
    reports/figures/eda_dashboard.png
    reports/figures/model_evaluation.png
    reports/figures/business_insights.png
    models/random_forest.pkl
    models/xgboost.pkl
"""

import sys
import os
import pandas as pd

# Add src to path so we can import our modules cleanly
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocess import run_preprocessing
from train import train_models, save_models
from evaluate import plot_eda, evaluate_models, plot_business_insights, print_final_summary


def main():
    print("\n" + "═" * 55)
    print("  CUSTOMER CHURN PREDICTION PIPELINE")
    print("  End-to-End ML — Preprocessing → Insights")
    print("═" * 55)

    DATA_PATH   = 'data/telco_churn.csv'
    FIGURES_DIR = 'reports/figures'
    MODELS_DIR  = 'models'

    # ── Step 1: EDA Visualisation ──────────────────────────
    print("\n[1/4] Generating exploratory analysis...")
    df_raw = pd.read_csv(DATA_PATH)
    plot_eda(df_raw, output_dir=FIGURES_DIR)

    # ── Step 2: Preprocessing ─────────────────────────────
    print("\n[2/4] Running preprocessing pipeline...")
    X_train, X_test, y_train, y_test, feature_names = run_preprocessing(
        filepath=DATA_PATH
    )

    # Build full dataset for cross-validation
    X_full = pd.concat([X_train, X_test])
    y_full = pd.concat([y_train, y_test])

    # ── Step 3: Training ───────────────────────────────────
    print("\n[3/4] Training models...")
    trained_models = train_models(X_train, y_train, X_full, y_full)
    save_models(trained_models, output_dir=MODELS_DIR)

    # ── Step 4: Evaluation & Insights ─────────────────────
    print("\n[4/4] Evaluating and generating insights...")
    results = evaluate_models(
        trained_models, X_test, y_test,
        feature_names=feature_names,
        output_dir=FIGURES_DIR
    )
    plot_business_insights(df_raw, output_dir=FIGURES_DIR)
    print_final_summary(results)


if __name__ == "__main__":
    main()
