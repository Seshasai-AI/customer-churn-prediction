"""
evaluate.py
─────────────────────────────────────────────────────────────
Model Evaluation, Visualisation & Business Insight Generation
for the Customer Churn Prediction Pipeline.

Author  : [Your Name]
Project : Customer Churn Prediction
─────────────────────────────────────────────────────────────

On the philosophy of evaluation
─────────────────────────────────
Evaluation is where a machine learning project either earns
its credibility or loses it. A model that looks impressive
on paper — high accuracy, tidy confusion matrix — can still
be useless or actively harmful in deployment.

This module is built around three questions:
  1. How well does the model actually distinguish churners
     from non-churners? (ROC AUC, Precision-Recall)
  2. What is the model getting wrong — and does it matter
     more to miss a churner or misclassify a loyal customer?
     (Confusion Matrix)
  3. What does this tell us about real customers that a
     retention team can act on? (Business Insights)
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score
)
import warnings
warnings.filterwarnings('ignore')

# ─── Visual Identity ───────────────────────────────────────
# A dark, data-journalism-inspired palette. Designed to look
# professional in both GitHub previews and slide presentations.
BG      = "#0D1117"   # deep background
CARD    = "#161B22"   # panel background
ACCENT1 = "#00D4FF"   # primary cyan — titles, highlights
ACCENT2 = "#FF6B6B"   # coral — churn / risk
ACCENT3 = "#FFD166"   # amber — secondary highlights
GREEN   = "#06D6A0"   # emerald — retention / positive outcomes
PURPLE  = "#9B5DE5"   # violet — feature importance mid-tier
TEXT    = "#E6EDF3"   # near-white body text
SUBTEXT = "#8B949E"   # muted labels and gridlines

COLORS_MODEL = {
    'Random Forest': ACCENT1,
    'XGBoost': ACCENT3
}


def _apply_chart_style():
    """Set a globally consistent dark-theme style for all plots."""
    plt.rcParams.update({
        'figure.facecolor':  BG,
        'axes.facecolor':    CARD,
        'axes.edgecolor':    '#30363D',
        'axes.labelcolor':   TEXT,
        'axes.titlecolor':   TEXT,
        'xtick.color':       SUBTEXT,
        'ytick.color':       SUBTEXT,
        'text.color':        TEXT,
        'grid.color':        '#21262D',
        'grid.linewidth':    0.6,
        'font.family':       'monospace',
    })


# ──────────────────────────────────────────────────────────
# FIGURE 1 — Exploratory Data Analysis
# ──────────────────────────────────────────────────────────

def plot_eda(df: pd.DataFrame, output_dir: str = '../reports/figures'):
    """
    Generate a six-panel EDA dashboard that tells the story
    of churn patterns before any modelling takes place.

    Parameters
    ----------
    df : pd.DataFrame
        Raw customer dataframe (before encoding).
    output_dir : str
        Directory to save the output figure.

    Design Rationale
    ────────────────
    Each panel answers a specific analytical question.
    The layout follows a narrative arc: who churns → when →
    why → how much they're paying → what services they use.
    This mirrors how a data analyst would present findings
    to a product or retention team.
    """
    _apply_chart_style()
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=(20, 14), facecolor=BG)
    fig.suptitle(
        "Understanding Who Leaves — and Why",
        fontsize=20, fontweight='bold', color=ACCENT1,
        y=0.98, fontfamily='monospace'
    )
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.48, wspace=0.40)

    # ── Panel A: How many customers are actually churning? ──
    ax0 = fig.add_subplot(gs[0, 0])
    churn_counts = df['Churn'].value_counts()
    wedges, _, autotexts = ax0.pie(
        churn_counts, autopct='%1.1f%%',
        colors=[ACCENT2, GREEN], startangle=90,
        wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=3),
        pctdistance=0.75,
        textprops={'color': TEXT, 'fontsize': 12, 'fontweight': 'bold'}
    )
    ax0.set_title("Overall Churn Rate\n(fewer than 1 in 5 customers left)",
                  color=ACCENT1, fontsize=10, pad=10)
    ax0.add_patch(plt.Circle((0, 0), 0.45, fc=CARD))
    ax0.text(0, 0.05, f"{churn_counts['Yes']:,}", ha='center',
             color=ACCENT2, fontsize=13, fontweight='bold')
    ax0.text(0, -0.18, "churned", ha='center', color=SUBTEXT, fontsize=9)
    ax0.legend(['Churned', 'Retained'], loc='lower center',
               frameon=False, labelcolor=TEXT, fontsize=9,
               bbox_to_anchor=(0.5, -0.08))

    # ── Panel B: Does staying longer make you less likely to leave? ──
    ax1 = fig.add_subplot(gs[0, 1])
    for label, color, lbl in zip(['No', 'Yes'], [GREEN, ACCENT2],
                                  ['Retained', 'Churned']):
        ax1.hist(df[df['Churn'] == label]['tenure'],
                 bins=25, alpha=0.75, color=color,
                 edgecolor='none', label=lbl)
    ax1.set_title("Tenure at Departure\n(churners leave early — most within 12 months)",
                  color=ACCENT1, fontsize=10)
    ax1.set_xlabel("Months with company")
    ax1.legend(frameon=False, labelcolor=TEXT, fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── Panel C: Are high-paying customers more likely to churn? ──
    ax2 = fig.add_subplot(gs[0, 2])
    parts = ax2.violinplot(
        [df[df['Churn'] == 'No']['MonthlyCharges'],
         df[df['Churn'] == 'Yes']['MonthlyCharges']],
        positions=[1, 2], showmedians=True, showextrema=False
    )
    for pc, col in zip(parts['bodies'], [GREEN, ACCENT2]):
        pc.set_facecolor(col)
        pc.set_alpha(0.7)
    parts['cmedians'].set_color(ACCENT3)
    parts['cmedians'].set_linewidth(2.5)
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(['Retained', 'Churned'])
    ax2.set_title("Monthly Charges Distribution\n(churners tend to pay more — a value perception issue?)",
                  color=ACCENT1, fontsize=10)
    ax2.set_ylabel("$ / month")
    ax2.grid(True, alpha=0.3)

    # ── Panel D: Does contract type predict churn? ──
    ax3 = fig.add_subplot(gs[0, 3])
    ct = df.groupby('Contract')['Churn'].apply(
        lambda x: (x == 'Yes').mean() * 100).reset_index()
    ct.columns = ['Contract', 'ChurnRate']
    bars = ax3.barh(ct['Contract'], ct['ChurnRate'],
                    color=[ACCENT2, ACCENT3, GREEN],
                    edgecolor='none', height=0.55)
    for bar, val in zip(bars, ct['ChurnRate']):
        ax3.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                 f'{val:.1f}%', va='center',
                 color=TEXT, fontsize=10, fontweight='bold')
    ax3.set_title("Churn Rate by Contract Type\n(month-to-month customers are 3× more likely to leave)",
                  color=ACCENT1, fontsize=10)
    ax3.set_xlabel("Churn Rate (%)")
    ax3.grid(True, alpha=0.3, axis='x')

    # ── Panel E: Is internet service quality driving churn? ──
    ax4 = fig.add_subplot(gs[1, 0])
    net = df.groupby('InternetService')['Churn'].apply(
        lambda x: (x == 'Yes').mean() * 100).reset_index()
    net.columns = ['Internet', 'ChurnRate']
    bars2 = ax4.bar(net['Internet'], net['ChurnRate'],
                    color=[PURPLE, ACCENT1, SUBTEXT],
                    edgecolor='none', width=0.55)
    for bar, val in zip(bars2, net['ChurnRate']):
        ax4.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.5,
                 f'{val:.1f}%', ha='center',
                 color=TEXT, fontsize=10, fontweight='bold')
    ax4.set_title("Churn by Internet Service\n(fiber optic users churn most despite paying premium prices)",
                  color=ACCENT1, fontsize=10)
    ax4.set_ylabel("Churn Rate (%)")
    ax4.tick_params(axis='x', rotation=15)
    ax4.grid(True, alpha=0.3, axis='y')

    # ── Panel F: Does being a senior citizen change the picture? ──
    ax5 = fig.add_subplot(gs[1, 1])
    sc = df.groupby('SeniorCitizen')['Churn'].apply(
        lambda x: (x == 'Yes').mean() * 100).reset_index()
    sc.columns = ['SeniorCitizen', 'ChurnRate']
    sc['Label'] = sc['SeniorCitizen'].map({0: 'Non-Senior', 1: 'Senior'})
    bars3 = ax5.bar(sc['Label'], sc['ChurnRate'],
                    color=[ACCENT1, ACCENT3], edgecolor='none', width=0.45)
    for bar, val in zip(bars3, sc['ChurnRate']):
        ax5.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.5,
                 f'{val:.1f}%', ha='center',
                 color=TEXT, fontsize=11, fontweight='bold')
    ax5.set_title("Churn Rate: Senior vs Non-Senior\n(senior customers have meaningfully higher attrition)",
                  color=ACCENT1, fontsize=10)
    ax5.set_ylabel("Churn Rate (%)")
    ax5.grid(True, alpha=0.3, axis='y')

    # ── Panel G: How do numeric features correlate with churn? ──
    ax6 = fig.add_subplot(gs[1, 2:])
    df_corr = df.copy()
    df_corr['ChurnBinary'] = (df_corr['Churn'] == 'Yes').astype(int)
    corr = df_corr[['tenure', 'MonthlyCharges', 'TotalCharges',
                     'SeniorCitizen', 'ChurnBinary']].corr()
    sns.heatmap(
        corr, mask=np.triu(np.ones_like(corr, dtype=bool)),
        cmap='coolwarm', annot=True, fmt='.2f', ax=ax6,
        linewidths=0.5, linecolor=BG,
        annot_kws={'color': TEXT, 'fontsize': 10}
    )
    ax6.set_title(
        "Feature Correlation Matrix\n"
        "(tenure negatively correlates with churn; charges positively)",
        color=ACCENT1, fontsize=10
    )
    ax6.set_xticklabels(ax6.get_xticklabels(), rotation=30, ha='right')
    ax6.set_yticklabels(ax6.get_yticklabels(), rotation=0)

    out_path = os.path.join(output_dir, 'eda_dashboard.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    plt.close()
    print(f"  📊 EDA dashboard saved → {out_path}")


# ──────────────────────────────────────────────────────────
# FIGURE 2 — Model Evaluation
# ──────────────────────────────────────────────────────────

def evaluate_models(models: dict, X_test, y_test,
                    feature_names: list,
                    output_dir: str = '../reports/figures') -> dict:
    """
    Compute evaluation metrics and generate a four-panel
    model evaluation dashboard.

    Parameters
    ----------
    models : dict
        {model_name: trained_model}
    X_test : pd.DataFrame
        Held-out test features.
    y_test : pd.Series
        True labels for test set.
    feature_names : list
        Column names of X_test.
    output_dir : str
        Where to save the output figure.

    Returns
    -------
    dict
        Computed metrics for each model (accuracy, AUC, etc.)
    """
    _apply_chart_style()
    os.makedirs(output_dir, exist_ok=True)

    results = {}

    print("\n" + "═" * 55)
    print("  MODEL EVALUATION")
    print("═" * 55)

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        ap  = average_precision_score(y_test, y_prob)

        results[name] = {
            'acc': acc, 'auc': auc, 'ap': ap,
            'y_pred': y_pred, 'y_prob': y_prob
        }

        print(f"\n  {name}")
        print(f"    Accuracy        : {acc*100:.2f}%")
        print(f"    ROC AUC         : {auc:.4f}")
        print(f"    Avg Precision   : {ap:.4f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=['Retained','Churned'])}")

    # ── Build evaluation dashboard ─────────────────────────
    fig = plt.figure(figsize=(22, 14), facecolor=BG)
    fig.suptitle(
        "How Well Can We Predict Who Will Leave?",
        fontsize=18, fontweight='bold', color=ACCENT1,
        y=0.98, fontfamily='monospace'
    )
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.48, wspace=0.42)

    # ROC Curves — the primary performance lens
    ax_roc = fig.add_subplot(gs[0, :2])
    for name in models:
        fpr, tpr, _ = roc_curve(y_test, results[name]['y_prob'])
        ax_roc.plot(fpr, tpr, lw=2.5, color=COLORS_MODEL[name],
                    label=f"{name}  (AUC = {results[name]['auc']:.3f})")
    ax_roc.plot([0, 1], [0, 1], '--', color=SUBTEXT, lw=1.2,
                label='No-skill baseline (AUC = 0.500)')
    ax_roc.fill_between(fpr, tpr, alpha=0.07, color=ACCENT1)
    ax_roc.set_title(
        "ROC Curve — How Well Does the Model Rank Churners?\n"
        "(a curve closer to the top-left corner is better)",
        color=ACCENT1, fontsize=11
    )
    ax_roc.set_xlabel("False Positive Rate (loyal customers incorrectly flagged)")
    ax_roc.set_ylabel("True Positive Rate (churners correctly identified)")
    ax_roc.legend(frameon=False, labelcolor=TEXT, fontsize=10)
    ax_roc.grid(True, alpha=0.3)

    # Precision-Recall — critical for imbalanced classes
    ax_pr = fig.add_subplot(gs[0, 2:])
    for name in models:
        prec, rec, _ = precision_recall_curve(y_test, results[name]['y_prob'])
        ax_pr.plot(rec, prec, lw=2.5, color=COLORS_MODEL[name],
                   label=f"{name}  (AP = {results[name]['ap']:.3f})")
    ax_pr.set_title(
        "Precision–Recall Curve — Performance on the Minority Class\n"
        "(more meaningful than accuracy when churners are rare)",
        color=ACCENT1, fontsize=11
    )
    ax_pr.set_xlabel("Recall (what fraction of churners did we catch?)")
    ax_pr.set_ylabel("Precision (of those we flagged, how many actually churned?)")
    ax_pr.legend(frameon=False, labelcolor=TEXT, fontsize=10)
    ax_pr.grid(True, alpha=0.3)

    # Confusion Matrices — understanding error types
    for i, name in enumerate(models):
        ax_cm = fig.add_subplot(gs[1, i])
        cm = confusion_matrix(y_test, results[name]['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    ax=ax_cm, cbar=False, linewidths=2, linecolor=BG,
                    xticklabels=['Predicted\nRetained', 'Predicted\nChurned'],
                    yticklabels=['Actually\nRetained', 'Actually\nChurned'],
                    annot_kws={'fontsize': 13, 'fontweight': 'bold',
                               'color': TEXT})
        ax_cm.set_title(
            f"{name}\nWhere Is the Model Right (and Wrong)?",
            color=ACCENT1, fontsize=11
        )

    # Feature Importance — what is the model actually learning?
    ax_fi = fig.add_subplot(gs[1, 2:])
    xgb_model = models['XGBoost']
    fi = pd.Series(xgb_model.feature_importances_,
                   index=feature_names).nlargest(12)
    bar_colors = [ACCENT1 if i < 3 else PURPLE if i < 7 else SUBTEXT
                  for i in range(len(fi))]
    bars_fi = ax_fi.barh(fi.index[::-1], fi.values[::-1],
                         color=bar_colors[::-1], edgecolor='none', height=0.65)
    for bar, val in zip(bars_fi, fi.values[::-1]):
        ax_fi.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                   f'{val:.3f}', va='center', color=TEXT, fontsize=8)
    ax_fi.set_title(
        "What Is XGBoost Actually Learning?\n"
        "Top 12 features by contribution to churn prediction",
        color=ACCENT1, fontsize=11
    )
    ax_fi.set_xlabel("Feature Importance Score")
    ax_fi.grid(True, alpha=0.3, axis='x')

    out_path = os.path.join(output_dir, 'model_evaluation.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    plt.close()
    print(f"\n  📊 Evaluation dashboard saved → {out_path}")

    return results


# ──────────────────────────────────────────────────────────
# FIGURE 3 — Business Insights
# ──────────────────────────────────────────────────────────

def plot_business_insights(df: pd.DataFrame,
                           output_dir: str = '../reports/figures'):
    """
    Translate model findings into three business-facing visuals
    that a retention team can interpret and act on directly.

    Parameters
    ----------
    df : pd.DataFrame
        Raw customer dataframe.
    output_dir : str
        Directory to save the output figure.

    Design Philosophy
    ─────────────────
    Insights are only valuable if they can be communicated to
    people who don't read confusion matrices. Each panel here
    is designed to answer a specific business question in plain
    language — "when do customers leave?", "does our support
    offering help?", "how much money is walking out the door?"
    """
    _apply_chart_style()
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=(20, 10), facecolor=BG)
    fig.suptitle(
        "From Model Outputs to Retention Strategy — Three Actionable Findings",
        fontsize=15, fontweight='bold', color=ACCENT1,
        y=0.98, fontfamily='monospace'
    )
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.40)

    # ── Insight 1: The First Year Is the Most Dangerous ─────
    ax1 = fig.add_subplot(gs[0])
    df['TenureBin'] = pd.cut(
        df['tenure'],
        bins=[0, 6, 12, 24, 36, 72],
        labels=['0–6\nmonths', '7–12\nmonths', '13–24\nmonths',
                '25–36\nmonths', '37–72\nmonths']
    )
    tb = df.groupby('TenureBin', observed=True)['Churn'].apply(
        lambda x: (x == 'Yes').mean() * 100
    ).reset_index()
    tb.columns = ['TenureBin', 'ChurnRate']
    bars1 = ax1.bar(
        tb['TenureBin'].astype(str), tb['ChurnRate'],
        color=[ACCENT2, ACCENT2, ACCENT3, GREEN, GREEN],
        edgecolor='none', width=0.6
    )
    for bar, val in zip(bars1, tb['ChurnRate']):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.5,
                 f'{val:.0f}%', ha='center',
                 color=TEXT, fontsize=11, fontweight='bold')
    ax1.set_title(
        "⏱  When Do Customers Leave?\n"
        "→ Churn peaks in the first 12 months\n"
        "   Recommendation: Invest in early onboarding",
        color=ACCENT1, fontsize=10, pad=12
    )
    ax1.set_ylabel("Churn Rate (%)")
    ax1.grid(True, alpha=0.3, axis='y')

    # ── Insight 2: Tech Support Reduces Churn Meaningfully ──
    ax2 = fig.add_subplot(gs[1])
    ts = df.groupby('TechSupport')['Churn'].apply(
        lambda x: (x == 'Yes').mean() * 100
    ).reset_index()
    ts.columns = ['TechSupport', 'ChurnRate']
    bars2 = ax2.bar(
        ts['TechSupport'], ts['ChurnRate'],
        color=[GREEN, ACCENT2, SUBTEXT],
        edgecolor='none', width=0.5
    )
    for bar, val in zip(bars2, ts['ChurnRate']):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.5,
                 f'{val:.0f}%', ha='center',
                 color=TEXT, fontsize=11, fontweight='bold')
    ax2.set_title(
        "🛡  Does Tech Support Help Retention?\n"
        "→ Subscribers churn significantly less\n"
        "   Recommendation: Bundle support into base plans",
        color=ACCENT1, fontsize=10, pad=12
    )
    ax2.set_ylabel("Churn Rate (%)")
    ax2.grid(True, alpha=0.3, axis='y')

    # ── Insight 3: How Much Monthly Revenue Is at Risk? ─────
    ax3 = fig.add_subplot(gs[2])
    churned  = df[df['Churn'] == 'Yes']['MonthlyCharges'].sum()
    retained = df[df['Churn'] == 'No']['MonthlyCharges'].sum()
    wedges3, _, autotexts3 = ax3.pie(
        [churned, retained], autopct='%1.1f%%',
        colors=[ACCENT2, GREEN], startangle=90,
        wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=3),
        pctdistance=0.75,
        textprops={'color': TEXT, 'fontsize': 12, 'fontweight': 'bold'}
    )
    ax3.add_patch(plt.Circle((0, 0), 0.45, fc=CARD))
    ax3.text(0, 0.1, f'${churned:,.0f}', ha='center',
             color=ACCENT2, fontsize=11, fontweight='bold')
    ax3.text(0, -0.18, 'monthly at risk', ha='center',
             color=SUBTEXT, fontsize=8)
    ax3.set_title(
        f"💸  How Much Revenue Is at Risk?\n"
        f"→ ${churned:,.0f}/month from churning customers\n"
        f"   This quantifies the value of a retention programme",
        color=ACCENT1, fontsize=10, pad=12
    )
    ax3.legend(['Revenue at Risk', 'Stable Revenue'],
               loc='lower center', frameon=False,
               labelcolor=TEXT, fontsize=9,
               bbox_to_anchor=(0.5, -0.06))

    out_path = os.path.join(output_dir, 'business_insights.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    plt.close()
    print(f"  📊 Business insights saved → {out_path}")


# ──────────────────────────────────────────────────────────
# SUMMARY REPORT
# ──────────────────────────────────────────────────────────

def print_final_summary(results: dict):
    """
    Print a clean, recruiter-readable summary of the project's
    outcomes to stdout.
    """
    best = max(results, key=lambda k: results[k]['auc'])

    print("\n" + "═" * 55)
    print("  PROJECT SUMMARY")
    print("═" * 55)

    for name, r in results.items():
        tag = "  🏆 BEST MODEL" if name == best else ""
        print(f"\n  {name}{tag}")
        print(f"    Accuracy  : {r['acc']*100:.2f}%")
        print(f"    ROC AUC   : {r['auc']*100:.2f}%")

    print("\n  Key Findings")
    print("  ─────────────────────────────────────────────")
    print("  • Month-to-month contract holders churn at ~3× the rate")
    print("    of customers on annual or two-year plans")
    print("  • Churn risk is highest in the first 12 months —")
    print("    early engagement programmes would have the highest ROI")
    print("  • Fiber optic users exhibit elevated churn despite paying")
    print("    premium prices, suggesting a service quality gap")
    print("  • Tech support subscribers are meaningfully more loyal —")
    print("    a strong case for bundling it into standard plans")
    print("  • Senior citizens show disproportionately high attrition,")
    print("    warranting a dedicated retention outreach programme")
    print("\n" + "═" * 55)
    print("  ✅ Evaluation complete")
    print("═" * 55 + "\n")
