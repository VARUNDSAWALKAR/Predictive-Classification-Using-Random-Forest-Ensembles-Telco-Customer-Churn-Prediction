# Predictive Classification Using Random Forest Ensembles

**AI Minor Project 4 — Unlox LMS**  
**Author:** Varun D Sawalkar  
**Dataset:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## Project Overview

This project applies a regularized, class-balanced **Random Forest Classifier** (`sklearn.ensemble.RandomForestClassifier`) to predict customer churn in the telecommunications industry. It implements an end-to-end machine learning workflow covering Exploratory Data Analysis (EDA), leakage-free preprocessing, stratified 80:20 splitting, 5-fold cross-validated hyperparameter tuning, industry-standard classification evaluation, and feature importance interpretation.

## Objective

- Analyze a real-world, imbalanced classification dataset (`7,043` customer records, `26.54%` churn rate).
- Clean and preprocess mixed numerical and categorical features without data leakage.
- Justify skipping feature scaling (`StandardScaler`) for tree-based ensembles.
- Train, tune, and compare a baseline vs. regularized/balanced Random Forest model.
- Evaluate classification performance using Confusion Matrix, Precision, Recall, F1-Score, ROC-AUC, and Feature Importance.

## Dataset Source

- **Name:** Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Source:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **Raw Size:** `7,043` rows × `21` columns (`1` identifier `customerID`, `19` input features, `1` binary target `Churn`)
- **Cleaned Size:** `7,021` unique profiles after dropping `customerID` and removing `22` exact feature+target duplicates
- **Data Quality Issues Resolved:** `11` whitespace-only strings in `TotalCharges` (all with `tenure == 0`) coerced to `NaN` and median-imputed strictly on training data (`$1,396.00`); `2.77:1` class imbalance addressed via `class_weight="balanced"` and stratified splitting.

## Technologies Used

- **Language:** Python 3.11+
- **Data & Modeling:** `pandas`, `numpy`, `scikit-learn`, `joblib`
- **Visualization:** `matplotlib`, `seaborn`
- **Notebook & Reporting:** Jupyter Notebook / Google Colab, HTML/CSS to PDF
- **Optional Web Demo:** HTML/CSS/JS frontend + Vercel Python Serverless Function (`webapp/`)

## Project Workflow

1. **Phase I – EDA:** Schema inspection, summary statistics, missing/blank string audit, IQR outlier analysis, target imbalance check, and 6 high-resolution plots (`images/01_*.png` – `06_*.png`).
2. **Phase II – Preprocessing:** Drop `customerID`, coerce `TotalCharges`, deduplicate, stratified 80:20 split (`5,616` train / `1,405` test), and leakage-free `ColumnTransformer` (`SimpleImputer` + `OneHotEncoder(drop='if_binary')`). `StandardScaler` is intentionally omitted because decision-tree threshold splits are invariant to monotonic feature scaling.
3. **Phase III – Model Development:** Baseline unconstrained Random Forest vs. 5-fold Stratified `RandomizedSearchCV` tuned model (`n_estimators=300`, `max_depth=8`, `min_samples_split=15`, `min_samples_leaf=4`, `class_weight='balanced'`, `random_state=42`).
4. **Phase IV – Evaluation & Interpretation:** Confusion matrix heatmap, Precision–Recall trade-off, F1-score, ROC-AUC curve, classification report, and top-15 Gini feature importances.

## Repository Structure

```text
ai_minor_project_4/
├── README.md
├── requirements.txt
├── data/
│   ├── README.md
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   └── telco_churn_random_forest.ipynb
├── src/
│   └── train_and_evaluate.py
├── images/
│   ├── 01_target_distribution.png
│   ├── 02_numerical_distributions.png
│   ├── 03_categorical_churn_rates.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_outlier_boxplots.png
│   ├── 06_feature_relationships.png
│   ├── 07_confusion_matrix.png
│   ├── 08_roc_curve.png
│   └── 09_feature_importance.png
├── results/
│   ├── metrics.json
│   ├── classification_report.txt
│   ├── feature_importances.csv
│   └── random_forest_churn_model.joblib
├── report/
│   └── Telco_Churn_Random_Forest_Technical_Report.pdf
├── viva/
│   └── VIVA_QA.md
└── webapp/
    ├── index.html
    ├── vercel.json
    ├── requirements.txt
    └── api/
        ├── predict.py
        └── random_forest_churn_model.joblib
```

## Installation & Execution Instructions

### Run Locally
```bash
git clone <your-repo-url>
cd ai_minor_project_4
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Run the complete Python training & evaluation pipeline
python src/train_and_evaluate.py

# Or launch the executed Jupyter Notebook
jupyter notebook notebooks/telco_churn_random_forest.ipynb
```

### Run in Google Colab
1. Open [Google Colab](https://colab.research.google.com/) and choose **File → Upload notebook**.
2. Upload `notebooks/telco_churn_random_forest.ipynb`.
3. Click **Runtime → Run all**. If the local CSV is absent, Cell 1 automatically downloads the canonical IBM/Kaggle Telco Customer Churn CSV and reproduces all tables, metrics, and charts.

## Model Performance (Verified Test Set, n = 1,405)

| Metric | Baseline Default RF | Tuned Balanced RF | Change |
| :--- | :---: | :---: | :---: |
| Train Accuracy | 99.77% | 78.69% | -21.08 pp (overfitting controlled) |
| Test Accuracy | 77.44% | 75.16% | -2.28 pp |
| Precision (Churn) | 59.86% | 52.04% | -7.82 pp |
| **Recall (Churn)** | **44.89%** | **78.76%** | **+33.87 pp** |
| **F1-Score (Churn)** | **0.5131** | **0.6267** | **+0.1136** |
| **ROC-AUC** | **0.8165** | **0.8427** | **+0.0262** |
| 5-Fold CV ROC-AUC | — | 0.8490 ± 0.0165 | Stable generalization |

**Confusion Matrix (Tuned RF):** `TN = 763 (54.3%)`, `FP = 270 (19.2%)`, `FN = 79 (5.6%)`, `TP = 293 (20.9%)`.

## Key Findings

1. **Contract commitment is the strongest predictor:** Month-to-month customers churn at **42.71%** vs. **11.27%** (one-year) and **2.83%** (two-year). `Contract_Month-to-month` accounts for **17.52%** of total Gini importance.
2. **Early-tenure vulnerability:** Median tenure for churned customers is **10.0 months** vs. **38.0 months** for retained customers (`tenure` importance: **11.46%**).
3. **Fiber optic & lack of value-added support:** Fiber optic subscribers churn at **41.89%** (vs. **18.96%** DSL), and customers without Online Security (`6.78%`) or Tech Support (`5.99%`) exhibit elevated churn risk.
4. **Class balancing is essential:** Adding `class_weight="balanced"` and depth regularization (`max_depth=8`) raised churn recall from **44.89%** to **78.76%**, catching **293 of 372** at-risk customers while cutting the train-test overfitting gap from `22.3` pp to `3.5` pp.

## Limitations

- **Snapshot data without temporal behavior:** The dataset lacks call-drop logs, support-ticket counts, or month-over-month usage trends.
- **Precision–Recall trade-off:** Maximizing recall yields `270` false positives (`52.04%` precision); production deployments should calibrate the probability threshold against retention-offer cost vs. customer lifetime value.
- **Gini importance bias & correlation vs. causation:** Mean Decrease in Impurity can favor high-cardinality or continuous features (`tenure`, `TotalCharges`) and reflects predictive association rather than causal impact.

