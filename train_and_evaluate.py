"""
AI Minor Project 4: Predictive Classification Using Random Forest Ensembles
Dataset: Telco Customer Churn (Kaggle: blastchar/telco-customer-churn)

End-to-end pipeline covering:
  Phase I   - Exploratory Data Analysis (EDA) & Data Quality Assessment
  Phase II  - Leakage-Free Data Preprocessing & Stratified 80:20 Split
  Phase III - Random Forest Model Development & Hyperparameter Tuning
  Phase IV  - Comprehensive Model Evaluation & Feature Importance Analysis
"""

import json
import os
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
IMG_DIR = BASE_DIR / "images"
RESULTS_DIR = BASE_DIR / "results"

IMG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Consistent publication palette (Deep Teal / Slate / Warm Amber-Coral)
PALETTE = {
    "primary": "#0F4C5C",    # Deep Teal
    "secondary": "#2E7D8C",  # Medium Teal
    "accent": "#D95D39",     # Warm Coral (Churn = Yes)
    "muted": "#5C6B73",      # Slate Gray
    "light": "#E8F1F2",      # Pale Ice
    "no_churn": "#1B6B7A",   # Retained
    "churn": "#D95D39",      # Churned
}

plt.rcParams.update({
    "figure.dpi": 220,
    "savefig.dpi": 220,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})


def load_data(path: Path) -> pd.DataFrame:
    """Load the Telco Customer Churn CSV dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download WA_Fn-UseC_-Telco-Customer-Churn.csv "
            "from https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
        )
    return pd.read_csv(path)


def run_eda(df_raw: pd.DataFrame) -> dict:
    """Phase I: Perform comprehensive EDA and generate high-resolution charts."""
    eda_summary = {}
    eda_summary["shape"] = {"rows": int(df_raw.shape[0]), "columns": int(df_raw.shape[1])}
    eda_summary["columns"] = list(df_raw.columns)
    eda_summary["dtypes_raw"] = {col: str(dtype) for col, dtype in df_raw.dtypes.items()}
    eda_summary["head_5"] = df_raw.head(5).to_dict(orient="records")
    eda_summary["tail_5"] = df_raw.tail(5).to_dict(orient="records")

    # Detect whitespace-only values in TotalCharges before coercion
    df = df_raw.copy()
    blank_total_charges = int((df["TotalCharges"].astype(str).str.strip() == "").sum())
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    missing_counts = df.isnull().sum()
    eda_summary["missing_values"] = {k: int(v) for k, v in missing_counts.items() if v > 0}
    eda_summary["blank_total_charges_strings"] = blank_total_charges
    eda_summary["duplicate_rows"] = int(df.duplicated().sum())
    eda_summary["duplicate_customer_ids"] = int(df["customerID"].duplicated().sum())

    # Identify numerical vs categorical features (excluding customerID and target Churn)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [c for c in df.columns if c not in num_cols + ["customerID", "Churn"]]
    eda_summary["numerical_features"] = num_cols
    eda_summary["categorical_features"] = cat_cols

    # Descriptive statistics
    desc_num = df[num_cols].describe().round(2)
    eda_summary["numerical_describe"] = desc_num.to_dict()

    # Target distribution
    target_counts = df["Churn"].value_counts()
    target_pct = (df["Churn"].value_counts(normalize=True) * 100).round(2)
    eda_summary["target_distribution"] = {
        k: {"count": int(target_counts[k]), "percent": float(target_pct[k])}
        for k in target_counts.index
    }
    eda_summary["imbalance_ratio"] = round(float(target_counts["No"] / target_counts["Yes"]), 2)

    # Outlier detection (IQR method) on numerical columns
    outliers_iqr = {}
    for col in num_cols:
        series = df[col].dropna()
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((series < lower) | (series > upper)).sum())
        outliers_iqr[col] = {
            "q1": round(float(q1), 2),
            "median": round(float(series.median()), 2),
            "q3": round(float(q3), 2),
            "iqr": round(float(iqr), 2),
            "outlier_count": n_out,
        }
    eda_summary["outliers_iqr"] = outliers_iqr

    # Inconsistent / redundant categories audit
    redundant_cats = {}
    for col in cat_cols:
        vals = df[col].unique().tolist()
        if any("No internet service" in str(v) or "No phone service" in str(v) for v in vals):
            redundant_cats[col] = [str(v) for v in vals]
    eda_summary["redundant_service_categories"] = redundant_cats

    # Key churn rate breakdowns for narrative reporting
    churn_flag = (df["Churn"] == "Yes").astype(int)
    df_viz = df.copy()
    df_viz["Churn_Num"] = churn_flag

    eda_summary["churn_by_contract"] = (
        df_viz.groupby("Contract")["Churn_Num"].mean().mul(100).round(2).to_dict()
    )
    eda_summary["churn_by_internet"] = (
        df_viz.groupby("InternetService")["Churn_Num"].mean().mul(100).round(2).to_dict()
    )
    eda_summary["churn_by_payment"] = (
        df_viz.groupby("PaymentMethod")["Churn_Num"].mean().mul(100).round(2).to_dict()
    )
    eda_summary["median_tenure_by_churn"] = (
        df_viz.groupby("Churn")["tenure"].median().round(1).to_dict()
    )
    eda_summary["median_monthly_by_churn"] = (
        df_viz.groupby("Churn")["MonthlyCharges"].median().round(2).to_dict()
    )

    # -----------------------------------------------------------------------
    # Visualization 1: Target Class Distribution
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.6, 3.6), constrained_layout=True)
    labels = ["No Churn (Retained)", "Churn (Attrited)"]
    counts = [target_counts["No"], target_counts["Yes"]]
    pcts = [target_pct["No"], target_pct["Yes"]]
    colors = [PALETTE["no_churn"], PALETTE["churn"]]
    bars = ax.bar(labels, counts, color=colors, width=0.52, edgecolor="white", linewidth=1.2)
    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 120,
            f"{cnt:,} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#1E293B",
        )
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_ylabel("Number of Customers")
    ax.set_title("Target Variable Distribution: Customer Churn Class Imbalance (2.77:1)")
    ax.grid(axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(IMG_DIR / "01_target_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Visualization 2: Numerical Feature Distributions by Churn
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), constrained_layout=True)
    num_titles = {
        "tenure": "Tenure (Months)",
        "MonthlyCharges": "Monthly Charges ($)",
        "TotalCharges": "Total Charges ($)",
    }
    for ax, col in zip(axes, num_cols):
        for label, color in [("No", PALETTE["no_churn"]), ("Yes", PALETTE["churn"])]:
            subset = df_viz.loc[df_viz["Churn"] == label, col].dropna()
            ax.hist(subset, bins=25, alpha=0.55, color=color, label=f"Churn: {label}", density=True)
            subset.plot.kde(ax=ax, color=color, linewidth=1.8, label="_nolegend_")
        ax.set_title(num_titles[col], fontsize=10.5)
        ax.set_xlabel("")
        ax.set_ylabel("Density" if col == "tenure" else "")
        ax.grid(axis="y", alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.savefig(IMG_DIR / "02_numerical_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Visualization 3: Categorical Feature Churn Rates (2x2 Panel)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), constrained_layout=True)
    cat_panels = [
        ("Contract", "Churn Rate by Contract Type"),
        ("InternetService", "Churn Rate by Internet Service"),
        ("PaymentMethod", "Churn Rate by Payment Method"),
        ("TechSupport", "Churn Rate by Tech Support"),
    ]
    for ax, (col, title) in zip(axes.flat, cat_panels):
        rates = df_viz.groupby(col)["Churn_Num"].mean().mul(100).sort_values(ascending=True)
        short_labels = [
            lbl.replace(" (automatic)", "\n(auto)").replace("No internet service", "No internet")
            for lbl in rates.index
        ]
        bar_colors = [PALETTE["churn"] if v >= 30 else PALETTE["no_churn"] for v in rates.values]
        bars = ax.barh(short_labels, rates.values, color=bar_colors, height=0.58)
        for bar, val in zip(bars, rates.values):
            ax.text(
                val + 1.0,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%",
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
                color="#1E293B",
            )
        ax.set_xlim(0, max(rates.values) * 1.24)
        ax.set_xlabel("Churn Rate (%)")
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="x", alpha=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.savefig(IMG_DIR / "03_categorical_churn_rates.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Visualization 4: Correlation Heatmap (Numerical + Binary Encoded Target)
    # -----------------------------------------------------------------------
    corr_df = df_viz[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn_Num"]].copy()
    corr_df.rename(columns={"Churn_Num": "Churn (Yes=1)"}, inplace=True)
    corr_matrix = corr_df.corr()
    eda_summary["correlation_with_churn"] = corr_matrix["Churn (Yes=1)"].round(3).to_dict()
    eda_summary["tenure_totalcharges_corr"] = round(float(corr_matrix.loc["tenure", "TotalCharges"]), 3)

    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.8,
        cbar_kws={"shrink": 0.82, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap: Numerical Features & Churn Target")
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    fig.savefig(IMG_DIR / "04_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Visualization 5: Outlier Box Plots by Churn Status
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), constrained_layout=True)
    for ax, col in zip(axes, num_cols):
        sns.boxplot(
            data=df_viz,
            x="Churn",
            y=col,
            hue="Churn",
            palette={"No": PALETTE["no_churn"], "Yes": PALETTE["churn"]},
            legend=False,
            width=0.5,
            fliersize=3,
            ax=ax,
        )
        ax.set_title(num_titles[col], fontsize=10.5)
        ax.set_xlabel("Churn")
        ax.set_ylabel("")
        ax.grid(axis="y", alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Outlier & Quartile Distribution by Churn Status", fontsize=12, fontweight="bold")
    fig.savefig(IMG_DIR / "05_outlier_boxplots.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Visualization 6: Feature Relationship Plot (Tenure Cohort x Contract)
    # -----------------------------------------------------------------------
    df_viz["TenureCohort"] = pd.cut(
        df_viz["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    )
    pivot = df_viz.pivot_table(
        index="TenureCohort", columns="Contract", values="Churn_Num", aggfunc="mean", observed=False
    ) * 100

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), constrained_layout=True)
    # Panel A: Heatmap of Churn Rate by Tenure Cohort & Contract
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.8,
        cbar_kws={"label": "Churn Rate (%)"},
        ax=axes[0],
    )
    axes[0].set_title("Churn Rate (%): Tenure x Contract", fontsize=10.5)
    axes[0].set_xlabel("Contract Type")
    axes[0].set_ylabel("Tenure Cohort")

    # Panel B: Tenure vs Monthly Charges Scatter (sampled for clarity)
    sample_df = df_viz.sample(n=1200, random_state=RANDOM_STATE)
    for label, color, marker in [("No", PALETTE["no_churn"], "o"), ("Yes", PALETTE["churn"], "^")]:
        sub = sample_df[sample_df["Churn"] == label]
        axes[1].scatter(
            sub["tenure"],
            sub["MonthlyCharges"],
            c=color,
            alpha=0.45,
            s=18,
            marker=marker,
            label=f"Churn: {label}",
            edgecolors="none",
        )
    axes[1].set_title("Tenure vs. Monthly Charges", fontsize=10.5)
    axes[1].set_xlabel("Tenure (Months)")
    axes[1].set_ylabel("Monthly Charges ($)")
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5, loc="lower right")
    axes[1].grid(alpha=0.5)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.savefig(IMG_DIR / "06_feature_relationships.png", bbox_inches="tight")
    plt.close(fig)

    return eda_summary


def build_and_evaluate_model(df_raw: pd.DataFrame) -> dict:
    """Phase II, III, IV: Preprocess without leakage, train/tune RF, and evaluate."""
    df = df_raw.copy()

    # 1. Drop non-predictive identifier
    df.drop(columns=["customerID"], inplace=True)

    # 2. Fix inconsistent data type: TotalCharges has 11 blank strings -> NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # 3. Remove exact duplicates if any
    n_before = len(df)
    df.drop_duplicates(inplace=True)
    n_removed_dups = n_before - len(df)

    # 4. Binary encode target variable
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["Churn"])

    num_features = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    cat_features = [c for c in X.columns if c not in num_features]

    # 5. Stratified 80:20 Train-Test Split BEFORE fitting any transformer (prevents data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # 6. Leakage-free ColumnTransformer (No StandardScaler: tree splits are scale-invariant)
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, cat_features),
        ]
    )

    # -----------------------------------------------------------------------
    # Baseline Model: Default Random Forest (unbalanced, unconstrained depth)
    # -----------------------------------------------------------------------
    baseline_pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    baseline_pipe.fit(X_train, y_train)
    base_pred = baseline_pipe.predict(X_test)
    base_prob = baseline_pipe.predict_proba(X_test)[:, 1]
    base_train_acc = accuracy_score(y_train, baseline_pipe.predict(X_train))

    baseline_metrics = {
        "train_accuracy": round(float(base_train_acc), 4),
        "test_accuracy": round(float(accuracy_score(y_test, base_pred)), 4),
        "precision": round(float(precision_score(y_test, base_pred)), 4),
        "recall": round(float(recall_score(y_test, base_pred)), 4),
        "f1_score": round(float(f1_score(y_test, base_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, base_prob)), 4),
    }

    # -----------------------------------------------------------------------
    # Tuned Model: Regularized & Class-Balanced Random Forest via Stratified 5-Fold CV
    # -----------------------------------------------------------------------
    rf_pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
    ])

    param_dist = {
        "classifier__n_estimators": [150, 200, 300, 400],
        "classifier__max_depth": [6, 8, 10, 12, 15],
        "classifier__min_samples_split": [5, 10, 15, 20],
        "classifier__min_samples_leaf": [2, 4, 6, 8],
        "classifier__class_weight": ["balanced", "balanced_subsample"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=rf_pipe,
        param_distributions=param_dist,
        n_iter=24,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    # Predictions on Train and Test
    y_train_pred = best_model.predict(X_train)
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # Cross-validation scores on training set for generalization check
    cv_roc_auc = cross_val_score(best_model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_f1 = cross_val_score(best_model, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)

    # Metrics
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    cls_report_dict = classification_report(y_test, y_pred, target_names=["No Churn", "Churn"], output_dict=True)
    cls_report_text = classification_report(y_test, y_pred, target_names=["No Churn", "Churn"])

    tuned_metrics = {
        "train_accuracy": round(float(accuracy_score(y_train, y_train_pred)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "cv_roc_auc_mean": round(float(cv_roc_auc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_roc_auc.std()), 4),
        "cv_f1_mean": round(float(cv_f1.mean()), 4),
        "cv_f1_std": round(float(cv_f1.std()), 4),
        "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "classification_report": cls_report_dict,
    }

    # Save classification report & model artifact
    (RESULTS_DIR / "classification_report.txt").write_text(cls_report_text, encoding="utf-8")
    joblib.dump(best_model, RESULTS_DIR / "random_forest_churn_model.joblib")

    # -----------------------------------------------------------------------
    # Feature Importances
    # -----------------------------------------------------------------------
    ohe = best_model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
    encoded_cat_names = list(ohe.get_feature_names_out(cat_features))
    all_feature_names = num_features + encoded_cat_names
    importances = best_model.named_steps["classifier"].feature_importances_

    fi_df = pd.DataFrame({
        "Feature": all_feature_names,
        "Importance": importances,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    fi_df["Importance_Pct"] = (fi_df["Importance"] * 100).round(2)
    fi_df.to_csv(RESULTS_DIR / "feature_importances.csv", index=False)

    # -----------------------------------------------------------------------
    # Visualization 7: Confusion Matrix Heatmap
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.0, 4.5), constrained_layout=True)
    total = cm.sum()
    annot = np.array([
        [f"TN\n{tn:,}\n({tn/total*100:.1f}%)", f"FP\n{fp:,}\n({fp/total*100:.1f}%)"],
        [f"FN\n{fn:,}\n({fn/total*100:.1f}%)", f"TP\n{tp:,}\n({tp/total*100:.1f}%)"],
    ])
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1.2,
        linecolor="white",
        xticklabels=["Predicted: No Churn", "Predicted: Churn"],
        yticklabels=["Actual: No Churn", "Actual: Churn"],
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("Confusion Matrix Heatmap — Tuned Random Forest (Test Set, n=1,405)")
    ax.set_xlabel("Predicted Class", fontweight="bold")
    ax.set_ylabel("Actual Class", fontweight="bold")
    fig.savefig(IMG_DIR / "07_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Visualization 8: ROC-AUC Curve (Tuned vs Baseline)
    # -----------------------------------------------------------------------
    fpr_tuned, tpr_tuned, _ = roc_curve(y_test, y_prob)
    fpr_base, tpr_base, _ = roc_curve(y_test, base_prob)

    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    ax.plot(
        fpr_tuned,
        tpr_tuned,
        color=PALETTE["primary"],
        linewidth=2.4,
        label=f"Tuned Balanced RF (AUC = {tuned_metrics['roc_auc']:.4f})",
    )
    ax.plot(
        fpr_base,
        tpr_base,
        color=PALETTE["accent"],
        linewidth=1.8,
        linestyle="--",
        label=f"Baseline Default RF (AUC = {baseline_metrics['roc_auc']:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.4, label="Random Classifier (AUC = 0.5000)")
    ax.fill_between(fpr_tuned, tpr_tuned, alpha=0.10, color=PALETTE["primary"])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR / Recall)")
    ax.set_title("ROC Curve — Customer Churn Classification")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(IMG_DIR / "08_roc_curve.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Visualization 9: Feature Importance Horizontal Bar Chart (Top 15)
    # -----------------------------------------------------------------------
    top_fi = fi_df.head(15).iloc[::-1]
    clean_names = [
        name.replace("_", " = ").replace(" = Yes", " (Yes)")
        for name in top_fi["Feature"]
    ]
    fig, ax = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
    bar_colors = [
        PALETTE["accent"] if i >= len(top_fi) - 5 else PALETTE["primary"]
        for i in range(len(top_fi))
    ]
    bars = ax.barh(clean_names, top_fi["Importance_Pct"], color=bar_colors, height=0.68)
    for bar, val in zip(bars, top_fi["Importance_Pct"]):
        ax.text(
            val + 0.25,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#1E293B",
        )
    ax.set_xlim(0, top_fi["Importance_Pct"].max() * 1.18)
    ax.set_xlabel("Relative Importance — Mean Decrease in Gini Impurity (%)")
    ax.set_title("Top 15 Most Influential Features (Random Forest Feature Importance)")
    ax.grid(axis="x", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(IMG_DIR / "09_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    # Clean best_params keys
    best_params_clean = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}

    return {
        "preprocessing": {
            "rows_after_dedup": int(len(df)),
            "duplicates_removed_after_id_drop": int(n_removed_dups),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_churn_rate_pct": round(float(y_train.mean() * 100), 2),
            "test_churn_rate_pct": round(float(y_test.mean() * 100), 2),
            "total_encoded_features": int(len(all_feature_names)),
            "median_total_charges_train": round(float(X_train["TotalCharges"].median()), 2),
        },
        "best_hyperparameters": best_params_clean,
        "baseline_rf": baseline_metrics,
        "tuned_rf": tuned_metrics,
        "top_15_features": fi_df.head(15).to_dict(orient="records"),
    }


def main():
    print("Loading Telco Customer Churn dataset...")
    df_raw = load_data(DATA_PATH)
    print(f"Loaded dataset with shape: {df_raw.shape}")

    print("Running Phase I: Exploratory Data Analysis...")
    eda_summary = run_eda(df_raw)

    print("Running Phases II-IV: Preprocessing, Random Forest Training & Evaluation...")
    model_results = build_and_evaluate_model(df_raw)

    full_results = {
        "dataset": {
            "name": "Telco Customer Churn",
            "kaggle_url": "https://www.kaggle.com/datasets/blastchar/telco-customer-churn",
            "filename": "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        },
        "eda": eda_summary,
        "modeling": model_results,
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(full_results, indent=2), encoding="utf-8")

    print("\n=== MODEL EVALUATION SUMMARY ===")
    print("Best Hyperparameters:", model_results["best_hyperparameters"])
    print("Baseline RF:", model_results["baseline_rf"])
    print("Tuned RF:   ", {k: v for k, v in model_results["tuned_rf"].items() if k != "classification_report"})
    print("\nTop 5 Features:")
    for f in model_results["top_15_features"][:5]:
        print(f"  - {f['Feature']}: {f['Importance_Pct']:.2f}%")
    print("\nAll charts and results saved successfully.")


if __name__ == "__main__":
    main()
