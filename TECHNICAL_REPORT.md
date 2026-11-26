# 🏛️ Corporate Bankruptcy Prediction: An End-to-End, Leakage-Free Machine Learning Architecture

**Author:** Mikail Radan  
**Domain:** Financial Risk Modeling & Applied Machine Learning  
**Dataset:** Taiwan Stock Exchange Corporate Financial Statements (1999–2009)  
**Primary Stack:** Python, Scikit-Learn (`1.9.0`), Pandas (`2.3.3`), NumPy (`2.3.4`), Matplotlib (`3.11.1`), Seaborn (`0.13.2`), Joblib (`1.5.3`), Streamlit (`1.67.0`)

---

## 📌 Executive Summary

Corporate insolvency prediction is a high-stakes financial classification problem characterized by severe class imbalance (`3.23%` bankruptcy rate) and highly asymmetric misclassification costs. In this study, we design, validate, serialize, and deploy an end-to-end Machine Learning pipeline to screen corporate bankruptcy risk across **6,819 publicly traded Taiwanese companies** using **95 raw financial and accounting ratios** (**94 active features** after zero-variance filtering).

By enforcing strict test-set quarantine prior to exploratory analysis, building a custom leakage-free feature engineering transformer (`FinancialFeatureEngineer` inside `src/features.py`), benchmarking 8 diverse classifier families on **PR-AUC (Average Precision)**, optimizing hyperparameters via 5-fold `GridSearchCV`, and calibrating the decision threshold strictly on out-of-fold training probabilities, our final **`HistGradientBoostingClassifier`** pipeline achieves:

- **Held-Out Test PR-AUC:** **`0.5242`** *(16.2× higher than the `0.0323` no-skill baseline)*
- **Held-Out Test ROC-AUC:** **`0.9616`**
- **Bankrupt Class Recall (`@0.015`):** **`68.18%`** (`30/44` unseen bankruptcies caught, vs. `21.03%` for an unbalanced `LogisticRegression` baseline)
- **Bankrupt Class Precision / F1-Score:** **`44.78%` Precision** (`30/67`) | **`0.5405` F1-Score**, flagging only **`2.80%`** (`37/1,320`) of healthy firms as false positives.

---

## 🎯 1. Problem Formulation & Evaluation Strategy

### 1.1 Dataset Architecture & Financial Taxonomy

The dataset comprises **6,819 corporate records** and **96 columns** (1 binary target variable `Bankrupt?` and 95 continuous/binary financial attributes derived from corporate balance sheets, income statements, and cash flow reports). To establish domain interpretability, the features are organized into seven core financial pillars:

| Financial Domain | Representative Features | Economic & Accounting Significance |
| :--- | :--- | :--- |
| **1. Target Variable** | `Bankrupt?` | Binary insolvency indicator (`0` = Healthy/Active, `1` = Bankrupt). |
| **2. Profitability Ratios** | `Net Income to Total Assets`, `ROA(A)`, `ROA(B)`, `ROA(C)`, `Operating Gross Margin` | Quantifies capital efficiency and the ability to generate net earnings from assets and revenue. |
| **3. Debt & Solvency** | `Debt ratio %`, `Borrowing dependency`, `Liability to Equity`, `Interest Coverage Ratio` | Measures financial leverage, long-term debt burden, and reliance on external financing. |
| **4. Liquidity & Working Capital** | `Current Ratio`, `Quick Ratio`, `Cash/Total Assets`, `Working Capital to Total Assets` | Evaluates short-term solvency and capacity to cover immediate liabilities with liquid assets. |
| **5. Operational Efficiency** | `Total Asset Turnover`, `Accounts Receivable Turnover`, `Inventory Turnover Rate` | Tracks the velocity at which assets, inventory, and receivables convert into operating cash. |
| **6. Cash Flow Metrics** | `Cash Flow to Total Assets`, `CFO to Assets`, `Cash Flow to Sales`, `Cash Flow to Liability` | Assesses actual cash generation from core operations relative to total debt obligations. |
| **7. Growth & Per-Share Metrics** | `Total Asset Growth Rate`, `Net Value Growth Rate`, `Persistent EPS in the Last Four Seasons` | Captures multi-period corporate expansion and earnings stability per share. |

### 1.2 The Imbalance Trap & Primary Metric Selection (`PR-AUC`)

A distributional audit reveals extreme target skewness:
- **Healthy Firms (`0`):** 6,599 companies (**96.77%**)
- **Bankrupt Firms (`1`):** 220 companies (**3.23%**)

In this rare-event regime, standard `Accuracy` is fundamentally misleading. A trivial majority-class classifier predicting `0` for every firm achieves **96.77% Accuracy** while failing to detect a single bankruptcy (**0.00% Recall** and **0.0323 PR-AUC**). Moreover, a **False Negative** (failing to flag an impending insolvency, leading to severe principal loss for lenders) is substantially costlier than a **False Positive** (triggering a manual credit-committee review).

While `ROC-AUC` remains valuable for global ranking, it can appear overly optimistic under extreme class imbalance because True Negatives dominate the False Positive Rate denominator. Therefore, our optimization and model-selection hierarchy is governed by:
1. **PR-AUC (Average Precision — Primary Metric):** Directly evaluates Precision–Recall ranking quality on the `3.23%` minority bankruptcy class.
2. **ROC-AUC:** Measures threshold-independent global separation between bankrupt and healthy firms.
3. **Recall, Precision & F1-Score (Class 1):** Quantify operational audit sensitivity versus false-alarm load at the locked deployment cutoff.

---

## 🛡️ 2. Data Governance & Leakage Prevention (Phase 1 — Cells 1 to 3)

- **Structural Hygiene & Zero-Variance Filtering (Cell 2):**
  - Confirmed zero missing values (`NaN = 0`) across all 6,819 records.
  - Sanitized column headers via `.str.strip()` to eliminate leading/trailing whitespace schema bugs.
  - Identified and dropped the constant zero-variance column `Net Income Flag` (identical value across all rows), leaving **94 active predictive features**.
- **Pre-Analysis Test Set Quarantine (Cell 3):**
  - Partitioned the dataset **before** any statistical profiling, correlation analysis, outlier visualization, feature engineering, or dimensionality reduction.
  - Applied stratified random splitting (`train_test_split`, `test_size=0.20`, `stratify=y`, `random_state=13`), quarantining **20%** (`X_test` = 1,364 firms, 44 bankruptcies) and allocating **80%** (`X_train` = 5,455 firms, 176 bankruptcies) for EDA, cross-validation, tuning, and threshold calibration.

---

## 🔍 3. Exploratory Data Analysis & Econometric Insights (Phase 2 — Cells 4 to 7)

All exploratory analyses were strictly restricted to `X_train` (5,455 firms):

### 3.1 Empirical Proof of the "Scaling Trap" (Cell 4)
Statistical profiling (`X_train.describe()`) exposed extreme scale heterogeneity across the 94 active features:
- **Minimum value:** `0.00`
- **Maximum value:** `10,000,000,000.00` ($10^{10}$)
- While most financial ratios lie within $[0, 1]$, exactly **23 features** (including `Operating Expense Rate`, `Research and development expense rate`, `Interest-bearing debt interest rate`, and `Total Asset Growth Rate`) exhibit raw magnitudes exceeding `100` and reaching $10^{10}$. Embedding log-compression and `StandardScaler` strictly inside a `Pipeline` prevents numerical dominance in regularized linear and distance-based learners without leaking validation statistics.

### 3.2 Linear Correlation Structure & Distributional Outliers (Cells 5 & 6)
Pearson correlation analysis against `Bankrupt?` (`eda_df.corr()`) identified the primary linear drivers of corporate solvency and distress:

| Top 5 Health Indicators (Negative Correlation) | Pearson $r$ | Top 5 Risk Indicators (Positive Correlation) | Pearson $r$ |
| :--- | :---: | :--- | :---: |
| `Net Income to Total Assets` | `-0.3206` | `Debt ratio %` | `+0.2526` |
| `ROA(A) before interest and % after tax` | `-0.2868` | `Borrowing dependency` | `+0.1968` |
| `ROA(B) before interest and depreciation after tax` | `-0.2737` | `Current Liability to Assets` | `+0.1966` |
| `ROA(C) before interest and depreciation before interest` | `-0.2589` | `Liability to Equity` | `+0.1829` |
| `Net worth/Assets` | `-0.2526` | `Current Liability to Current Assets` | `+0.1734` |

Comparative boxplots (Cell 6, saved to `images/eda_distributions_outliers.png`) confirmed clear median separation between healthy and bankrupt firms while revealing heavy-tailed outliers inherent to corporate accounting filings.

### 3.3 Multicollinearity & Principal Component Analysis (Cell 7)
Because multiple accounting ratios share overlapping balance-sheet numerators and denominators, we fitted PCA on standardized training data (`X_train_scaled`). Cumulative variance analysis (`images/pca_cumulative_variance.png`) showed that **52 principal components** are needed to capture at least **95%** of total variance across the 94 original features, confirming strong multicollinearity.

---

## ⚙️ 4. Feature Engineering, Multi-Model CV & Tuning (Phase 3 — Cells 8 to 12)

### 4.1 Baseline Benchmarking (Cell 8)
Two lower-bound benchmarks were established on `X_train` via 5-fold CV:
- **Naive Majority Predictor:** `0.9677` Accuracy, `0.0000` Recall, `0.0323` PR-AUC, `0.5000` ROC-AUC.
- **Unbalanced `LogisticRegression` Pipeline (`StandardScaler` + `LogisticRegression`):** `0.9666` Accuracy, `0.8815` ROC-AUC, `0.3502` PR-AUC, `0.2838` F1-Score, and only **`0.2103` Recall** (missing nearly 79% of bankruptcies).

### 4.2 Leakage-Free Feature Engineering Ablation (Cell 8.1 — `src/features.py`)
We implemented a custom Scikit-Learn transformer (`FinancialFeatureEngineer`, inheriting `BaseEstimator` and `TransformerMixin`) that creates **6 domain financial interaction ratios** and applies a **signed `log1p` transformation** to heavy-tailed columns identified strictly inside each training fold.

Evaluating 4 feature strategies under 5-fold CV proved:
- Adding domain interaction ratios + signed `log1p` while retaining correlated ratios (`drop_high_corr=False`) improved **PR-AUC** across both linear (`0.3442` → **`0.3576`**) and tree-based (`0.3934` → **`0.4013`**) models.
- Replacing raw financial ratios with PCA components degraded tree-based `PR-AUC` (`0.3450`), as orthogonal projections obscured sharp axis-aligned accounting thresholds.
- Accordingly, `FinancialFeatureEngineer(drop_high_corr=False)` was locked as step 1 of the production `Pipeline`.

### 4.3 Multi-Model Benchmark Across 8 Families (Cells 9 & 10)
We benchmarked **8 diverse classifier families** inside the unified leakage-free `Pipeline` (`FinancialFeatureEngineer` → `StandardScaler` → Classifier) using 5-fold stratified CV (`images/model_comparison_cv.png`). Gradient boosting ensembles dominated linear, distance-based, margin-based, and bagging baselines:
- **Top-Ranked Family:** **`HistGradientBoostingClassifier`** ranked #1 on our primary metric with **CV PR-AUC = `0.4514`**, **CV F1-Score = `0.4591`**, and **CV ROC-AUC = `0.9298`**.

### 4.4 Hyperparameter Optimization via `GridSearchCV` (Cell 11)
Optimizing `HistGradientBoostingClassifier` inside the full pipeline via 5-fold `GridSearchCV` directly targeting `scoring='average_precision'` (`PR-AUC`) produced substantial gains:
- **Optimal Hyperparameters:** `learning_rate=0.1`, `max_iter=200`, `max_depth=7`, `min_samples_leaf=15`, `l2_regularization=0.0`, `class_weight='balanced'`
- **Best 5-Fold CV PR-AUC:** **`0.5050`** *(+0.0536 over default `HistGradientBoosting`)*
- **Best 5-Fold CV ROC-AUC:** **`0.9335`**

### 4.5 Out-of-Fold Decision Threshold Calibration (Cell 12)
Because `HistGradientBoostingClassifier` under severe class imbalance concentrates distress signals in the lower probability range, relying on the default `0.50` cutoff severely suppresses Recall. Using strictly out-of-fold training predictions (`cross_val_predict`, 5 folds on `X_train`; `images/threshold_calibration.png`) so no model ever scored its own training samples:
- **Locked Decision Cutoff:** **`chosen_threshold = 0.015`**
- **Out-of-Fold CV Performance (`@0.015`):** **Recall = `0.5966`**, **Precision = `0.4008`**, **F1-Score = `0.4795`**.

| Modeling Progression Stage | Evaluation Split | PR-AUC (Primary) | ROC-AUC | Recall (Class 1) | Precision (Class 1) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Majority Baseline | 5-Fold CV (Train) | `0.0323` | `0.5000` | `0.0000` | `0.0000` | `0.0000` |
| Default Unbalanced `LogisticRegression` | 5-Fold CV (Train) | `0.3502` | `0.8815` | `0.2103` | — | `0.2838` |
| Default `HistGradientBoosting` Pipeline | 5-Fold CV (Train) | `0.4514` | `0.9298` | — | — | `0.4591` |
| Tuned `HistGradientBoosting` (`GridSearchCV`) | 5-Fold CV (Train) | `0.5050` | `0.9335` | `0.5966` *(OOF @0.015)* | `0.4008` *(OOF @0.015)* | `0.4795` *(OOF @0.015)* |
| **Final Locked Pipeline (`@0.015`)** | **Held-Out Test (20%)** | **`0.5242`** | **`0.9616`** | **`0.6818`** *(30/44)* | **`0.4478`** *(30/67)* | **`0.5405`** |

---

## 🏆 5. Final Unseen Test Set Evaluation (Phase 4 — Cell 13)

Unlocking the quarantined test set (`X_test` = 1,364 firms: 1,320 healthy, 44 bankrupt) **for the first and only time** with our tuned `HistGradientBoostingClassifier` pipeline and locked threshold (`0.015`) yielded strong out-of-sample generalization:

- **Final Test ROC-AUC:** **`0.9616`** *(vs. `0.9335` 5-fold CV)*
- **Final Test PR-AUC:** **`0.5242`** *(vs. `0.5050` 5-fold CV)*
- *Note on Variance:* Because `X_test` contains only 44 bankrupt firms, point estimates naturally carry sampling variance; the close alignment between CV (`0.5050`) and Test (`0.5242`) PR-AUC confirms the absence of overfitting or leakage.

| Class Label | Precision | Recall (Sensitivity) | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`0` (Healthy Firms)** | `0.99` | `0.97` | `0.98` | `1,320` |
| **`1` (Bankrupt Firms)** | `0.45` (`44.78%`) | `0.68` (`68.18%`) | `0.54` (`0.5405`) | `44` |
| **Overall Accuracy** | — | — | `0.96` (`96.26%`) | `1,364` |
| **Macro Average** | `0.72` | `0.83` | `0.76` | `1,364` |
| **Weighted Average** | `0.97` | `0.96` | `0.97` | `1,364` |

---

## 🔬 6. Error Analysis, Permutation Importance & Limitations (Cell 14)

### 6.1 Confusion Matrix Decomposition
- **True Negatives (`TN = 1,283`):** Healthy firms accurately cleared (**97.20%** specificity; only **2.80%** false positive rate).
- **True Positives (`TP = 30`):** Unseen bankrupt firms successfully detected (**68.18%** sensitivity).
- **False Positives (`FP = 37`):** Healthy firms flagged for human credit review.
- **False Negatives (`FN = 14`):** Bankrupt firms missed by the model.

### 6.2 Top 10 Financial Drivers (Permutation Importance on `PR-AUC`)
Because `HistGradientBoostingClassifier` does not expose impurity-based `feature_importances_`, we computed model-agnostic **Permutation Importance** (`scoring='average_precision'`, `n_repeats=10`, `random_state=13`, saved to `images/feature_importances.png`) on the held-out test set to measure the exact mean drop in `PR-AUC` when each ratio is shuffled:

1. `Debt ratio %` *(largest PR-AUC impact)*
2. `Interest-bearing debt interest rate`
3. `Borrowing dependency`
4. `ROA(C) before interest and depreciation before interest`
5. `Non-industry income and expenditure/revenue`
6. `Quick Ratio`
7. `Net Income to Total Assets`
8. `Cash/Total Assets`
9. `Cash Flow to Sales`
10. `Revenue per person`

*Interpretation Note:* Permutation importance measures predictive contribution to the pipeline's `PR-AUC` and does not imply causal impact.

### 6.3 Case-Level Inspection of Worst False Negatives
Isolating the 5 missed bankruptcies (`FN`) with the lowest predicted probabilities reveals why static accounting ratios have an inherent performance ceiling:

| Sample Index | `Borrowing dependency` | `Interest-bearing debt interest rate` | `Debt ratio %` | Actual Class | Predicted Proba | Predicted Class |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3059` | `0.385563` | `0.000190` | `0.212958` | `1` | `0.0000` | `0` |
| `2523` | `0.400875` | `0.000818` | `0.230674` | `1` | `0.0000` | `0` |
| `3114` | `0.374804` | `0.000552` | `0.122623` | `1` | `0.0001` | `0` |
| `1213` | `0.379616` | `0.000604` | `0.143332` | `1` | `0.0004` | `0` |
| `2392` | `0.377874` | `0.000407` | `0.161200` | `1` | `0.0004` | `0` |

### 6.4 Honest Domain Limitations
1. **Sudden Distress vs. Modest Historical Ratios (False Negatives):** Records such as `3114` (`Debt ratio % = 0.1226`) and `1213` (`Debt ratio % = 0.1433`) reported low-to-moderate leverage and near-zero interest-bearing debt rates prior to failure. Static financial statements cannot observe sudden liquidity freezes, governance fraud, litigation shocks, or off-balance-sheet liabilities.
2. **Precision–Recall Trade-Off (False Positives):** Operating at `0.015` flags `37` healthy firms (`FP`) to capture `30` bankruptcies (`TP`, `Precision = 44.78%`). This system is strictly an **early-warning triage aid** to prioritize human auditing bandwidth—never an autonomous credit-rejection engine.
3. **Score Calibration & Imbalance Weighting:** Because `class_weight='balanced'` is enabled, `predict_proba` outputs function as relative distress **risk scores** rather than calibrated actuarial default probabilities.
4. **Temporal & Jurisdictional Scope:** Trained on Taiwan Stock Exchange filings from 1999–2009; deployment to modern economic cycles or other jurisdictions requires retraining, threshold recalibration, and continuous data-drift monitoring.

---

## 🚀 7. Production Serialization, Reproducibility & Deployment (Cells 15–16 & `app/App.py`)

### 7.1 Artifact Serialization & Reload Verification (Cell 15)
- **Compressed Pipeline:** Serialized the complete `best_pipeline` (`FinancialFeatureEngineer` + `StandardScaler` + tuned `HistGradientBoostingClassifier`) to `models/taiwan_bankruptcy_pipeline.joblib` using `joblib.dump(..., compress=3)`.
- **Deployment Metadata Contract:** Exported `models/model_metadata.json` storing the locked decision threshold (`0.015`) and verified CV/Test benchmark metrics so production inference never hardcodes stale cutoffs.
- **Health Check:** Reloaded the serialized pipeline and verified bit-consistent predictions across 5 holdout samples (`[0.0000, 0.6352, 0.0019, 0.0000, 0.0000]`, `np.allclose = True`).

### 7.2 Locked Environment Dependencies (Cell 16)
Auto-generated a version-locked `requirements.txt` (`==`) matching the exact development runtime:
`numpy==2.3.4`, `pandas==2.3.3`, `matplotlib==3.11.1`, `seaborn==0.13.2`, `scikit-learn==1.9.0`, `joblib==1.5.3`, `streamlit==1.67.0`.

### 7.3 Interactive Production Interface (`app/App.py`)
The serialized pipeline and metadata contract are served via a 5-section Dark Command-Center Streamlit application (`app/App.py`) that ensures `BASE_DIR` is registered on `sys.path` for seamless `src.features.FinancialFeatureEngineer` unpickling:
- **Batch CSV Audit:** Vectorized scoring capable of processing all `6,819+` rows in under a second, complete with live `st.session_state` persistence, red/green portfolio alert banners, risk-sorted audit ledger, one-click High-Risk/Healthy filtering, donut & leverage scatter visualizations, and CSV export.
- **Realistic Scenario Stress Testing:** Eliminates healthy-median bias by offering three baseline firm profiles (*Healthy*, *Watchlist*, *Distressed*), anomaly-filtered slider bounds, and a **Sync Correlated Ratios** toggle (`|r| >= 0.45`) that propagates realistic accounting shocks across linked balance-sheet ratios.
- **Historical Audit, User Guide & Model Specs:** Enables record-level ground-truth comparison, provides a non-technical 4-step user handbook with a 6-ratio financial glossary, and displays verified notebook evaluation charts directly from `images/`.