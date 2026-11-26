# 🏛️ Corporate Bankruptcy Risk Intelligence

**End-to-end, leakage-free Machine Learning pipeline and interactive Streamlit Command Center for corporate bankruptcy early-warning screening.**

[![Live Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://bankruptcy-prediction-mrhk.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

🔗 **Live Web Application:** [Corporate Bankruptcy Risk Intelligence Platform](https://bankruptcy-prediction-mrhk.streamlit.app/)  
📄 **Deep-Dive Documentation:** [Engineering & Technical Report (`TECHNICAL_REPORT.md`)](TECHNICAL_REPORT.md)

This repository is organized into two integrated parts:
- **Part 1 — Machine Learning Pipeline & Notebook:** Leakage-free feature engineering (`FinancialFeatureEngineer`), 8-family cross-validation benchmark, `GridSearchCV` optimization on `PR-AUC`, out-of-fold threshold calibration, error analysis, and reproducible serialization.
- **Part 2 — Streamlit Risk Command Center (`app/App.py`):** Interactive dark-theme web dashboard supporting batch CSV portfolio audits, realistic correlated stress testing, historical firm inspection, and a built-in user handbook.

---

## 📁 Repository Structure

```text
Bankruptcy-Prediction/
├── app/
│   └── App.py                              # Streamlit Risk Command Center dashboard
├── data/
│   └── Taiwanese Bankruptcy.csv            # Dataset (6,819 firms, 95 raw financial ratios)
├── images/
│   ├── app.png                             # Live dashboard preview
│   ├── eda_distributions_outliers.png      # Train-only class imbalance & ratio distributions
│   ├── pca_cumulative_variance.png         # Multicollinearity & PCA variance analysis
│   ├── model_comparison_cv.png             # 5-fold CV benchmark across 8 model families
│   ├── threshold_calibration.png           # Out-of-fold precision/recall threshold trade-off
│   └── feature_importances.png             # Top 10 financial drivers (Permutation Importance)
├── models/
│   ├── taiwan_bankruptcy_pipeline.joblib   # Compressed (compress=3) end-to-end pipeline
│   └── model_metadata.json                 # Locked decision threshold (0.015) & final metrics
├── notebooks/
│   └── bankruptcy-prediction.ipynb         # Complete 16-cell reproducible workflow
├── src/
│   ├── __init__.py
│   └── features.py                         # Custom sklearn FinancialFeatureEngineer transformer
├── README.md                               # Project overview & quick-start guide
├── TECHNICAL_REPORT.md                     # Detailed engineering report & ablation decisions
└── requirements.txt                        # Version-locked (==) production dependencies
```

---

# Part 1: Machine Learning Pipeline & Notebook

## 📋 1. Dataset & Problem Overview

- **Dataset:** Taiwanese Bankruptcy Prediction (Taiwan Stock Exchange, 1999–2009)
- **Samples & Features:** 6,819 companies across 95 raw financial ratios (**94 active features** after dropping the zero-variance column `Net Income Flag`) and 1 binary target (`Bankrupt?`).
- **Missing Values:** 0 missing (`NaN`) values.
- **Extreme Class Imbalance:** 6,599 Healthy firms (**96.77%**) vs. 220 Bankrupt firms (**3.23%**).
- **Primary Evaluation Metric (`PR-AUC`):** Standard `Accuracy` is misleading—a naive predictor guessing `0` (Healthy) for every company achieves **96.77% Accuracy** with **0.0000 Recall** and a no-skill **0.0323 PR-AUC**. Therefore, modeling and tuning optimize **PR-AUC (Average Precision)** alongside **Recall**, **F1-Score**, and **ROC-AUC**.

---

## 🗺️ 2. Leakage-Free Methodology (16-Cell Workflow)

1. **Setup & Test Quarantine (Phase 1, Cells 1–3):**
   - Cleaned trailing/leading column whitespace and removed the constant zero-variance column `Net Income Flag`.
   - Quarantined **20% of the dataset** (`X_test` = 1,364 firms with 44 bankruptcies; `X_train` = 5,455 firms) using stratified splitting (`stratify=y`, `random_state=13`) before any EDA or preprocessing to guarantee zero data leakage.

2. **Exploratory Data Analysis — Train Set Only (Phase 2, Cells 4–7):**
   - **Proving the Scaling Trap:** Identified 23 operational and growth metrics with raw magnitudes reaching up to $10^{10}$ alongside normalized ratios in $[0, 1]$, proving why scaling inside a `Pipeline` is mandatory.
   - **Distributions & Multicollinearity:** Profitability ratios (`Net Income to Total Assets`, `ROA`) strongly correlate with financial health, while leverage ratios (`Debt ratio %`, `Borrowing dependency`) correlate with distress. PCA showed 52 components are required to capture 95% of total variance, confirming heavy multicollinearity across accounting ratios.

3. **Feature Engineering, Multi-Model CV & Tuning (Phase 3, Cells 8–12):**
   - **Custom Transformer (`src/features.py`):** Built `FinancialFeatureEngineer` (leakage-free sklearn `BaseEstimator` / `TransformerMixin`) to generate 6 domain interaction ratios and apply signed `log1p` transforms strictly inside CV folds. Ablation across 4 strategies proved `drop_high_corr=False` lifted 5-fold CV `PR-AUC` for both linear (`0.3442` → `0.3576`) and tree-based (`0.3934` → `0.4013`) models, whereas PCA degraded tree performance (`0.3450`).
   - **8-Family Model Benchmark:** Evaluated 8 diverse classifier families inside the full `Pipeline` (`FinancialFeatureEngineer` → `StandardScaler` → Classifier) via 5-fold CV. **`HistGradientBoostingClassifier`** ranked #1 on our primary metric (**CV PR-AUC = 0.4514**, **F1 = 0.4591**, **ROC-AUC = 0.9298**).
   - **Hyperparameter Tuning (`GridSearchCV`):** Optimizing `HistGradientBoostingClassifier` (`cv=5`, `scoring='average_precision'`) lifted CV **PR-AUC** to **0.5050** and **ROC-AUC** to **0.9335** (`learning_rate=0.1`, `max_iter=200`, `max_depth=7`, `min_samples_leaf=15`, `l2_regularization=0.0`, `class_weight='balanced'`).
   - **Out-of-Fold Threshold Calibration:** Inspected out-of-fold probabilities (`cross_val_predict`) strictly on `X_train` and locked **`chosen_threshold = 0.015`** (OOF Recall = `0.5966`, Precision = `0.4008`, F1 = `0.4795`) prior to touching the test set.

| Modeling Stage | Evaluation Split | PR-AUC (Primary) | ROC-AUC | Recall (Class 1) | Precision (Class 1) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Majority Baseline | 5-Fold CV (Train) | `0.0323` | `0.5000` | `0.0000` | `0.0000` | `0.0000` |
| Unbalanced `LogisticRegression` | 5-Fold CV (Train) | `0.3502` | `0.8815` | `0.2103` | — | — |
| Default `HistGradientBoosting` Pipeline | 5-Fold CV (Train) | `0.4514` | `0.9298` | — | — | `0.4591` |
| Tuned `HistGradientBoosting` (`GridSearchCV`) | 5-Fold CV (Train) | `0.5050` | `0.9335` | `0.5966` *(OOF @0.015)* | `0.4008` *(OOF @0.015)* | `0.4795` *(OOF @0.015)* |
| **Final Locked Pipeline (`threshold = 0.015`)** | **Held-Out Test (20%)** | **`0.5242`** | **`0.9616`** | **`0.6818`** *(30/44)* | **`0.4478`** *(30/67)* | **`0.5405`** |

<p align="center">
  <img src="images/model_comparison_cv.png" width="48%" alt="5-Fold CV Model Comparison" />
  <img src="images/threshold_calibration.png" width="48%" alt="Out-of-Fold Threshold Calibration" />
</p>

---

## 🏆 3. Final Held-Out Test Evaluation & Explainability (Phase 4, Cells 13–14)

Unlocking the quarantined test set (`1,364` firms, including `44` bankruptcies) **once** at the locked cutoff (`0.015`):

- **Test PR-AUC:** **`0.5242`** *(16.2× higher than the 0.0323 no-skill baseline)*
- **Test ROC-AUC:** **`0.9616`**
- **Bankrupt Class (1) Recall:** **`68.18%`** (`30` of `44` bankruptcies caught; `14` missed)
- **Bankrupt Class (1) Precision / F1:** **`44.78%` Precision** | **`0.5405` F1-Score**
- **Confusion Matrix:** `TN = 1,283` | `FP = 37` *(only 2.8% false positive rate)* | `FN = 14` | `TP = 30` (`96%` overall accuracy)

### Key Financial Drivers (Permutation Importance on PR-AUC)

![Top 10 Financial Drivers](images/feature_importances.png)

Permutation importance on the held-out test set confirms that leverage and borrowing cost signals—led by **`Debt ratio %`**, **`Interest-bearing debt interest rate`**, **`Borrowing dependency`**, **`ROA(C)`**, and **`Quick Ratio`**—drive the largest gains in `PR-AUC`.

---

## ⚠️ 4. Error Analysis & Honest Model Limitations

1. **False Negatives (Modest Historical Ratios):** Inspecting the worst missed bankruptcies reveals failed firms that still reported moderate leverage (`Debt ratio %` around `0.12–0.23`) and near-zero interest-bearing debt rates in their latest statements. Static accounting ratios cannot capture sudden liquidity freezes, governance fraud, macroeconomic shocks, or off-balance-sheet liabilities.
2. **Precision–Recall Trade-Off (False Positives):** Because bankruptcies account for only `3.23%` of firms, optimizing for early-warning sensitivity flags `37` healthy firms (`FP`) alongside `30` true bankruptcies (`TP`). This model is designed strictly as an **early-warning screening tool** for auditors and credit committees—not an automated loan-rejection system.
3. **Temporal & Geographic Scope:** Trained on Taiwan Stock Exchange filings from 1999–2009; applying this pipeline to other regions or modern market regimes requires retraining, recalibration, and drift monitoring.

---

## 🚀 5. Quick Start: Running Inference in Python

```python
import json
from pathlib import Path
import joblib
import pandas as pd

# 1. Load the serialized pipeline (src/features.py must be importable from repo root)
pipeline = joblib.load("models/taiwan_bankruptcy_pipeline.joblib")
metadata = json.loads(Path("models/model_metadata.json").read_text(encoding="utf-8"))
threshold = metadata["chosen_threshold"]  # 0.015

# 2. Score new companies (X_new must contain the 94 cleaned financial ratio columns)
risk_scores = pipeline.predict_proba(X_new)[:, 1]
flagged_high_risk = (risk_scores >= threshold).astype(int)
```

---

# Part 2: Streamlit Risk Command Center (`app/App.py`)

![Bankruptcy Risk Command Center](images/app.png)

`app/App.py` wraps the serialized `HistGradientBoostingClassifier` pipeline and `models/model_metadata.json` in a Dark Navy Command-Center interface built for credit analysts and non-technical stakeholders.

## ✨ Dashboard Capabilities

- **📥 Batch CSV Audit:** Upload corporate financial statements (or test immediately with the built-in 3-firm template), edit key drivers live in an interactive table, and run instant vectorized scoring. Includes a prominent red/green portfolio alert bar, auto-sorted risk ledger with visual progress bars and `🚨 HIGH RISK` / `✅ HEALTHY` badges, one-click status filtering, portfolio donut & leverage scatter charts, and CSV export.
- **🎛️ Interactive Stress Testing:** Start from three realistic baseline firm profiles (*Healthy*, *Watchlist*, or *Distressed*) and adjust the top 6 Permutation-Importance drivers with live gauge feedback. Includes a **Realistic Mode (Sync Correlated Ratios)** toggle that propagates proportional shocks across strongly correlated balance-sheet metrics (`|r| >= 0.45`) instead of freezing linked ratios.
- **🏢 Historical Company Audit:** Inspect any of the 6,819 historical firms by index, compare its top financial drivers against dataset medians, and benchmark the live risk score against its real historical outcome.
- **📘 User Guide (Start Here):** A beginner-friendly 4-step handbook, glossary of the 6 key financial drivers, explanation of why the default threshold is calibrated to `0.015`, and verdict interpretation rules.
- **⚙️ Model Specs & Artifacts:** Live architecture summary, locked hyperparameters, honest disclaimers, and verified evaluation charts generated from the notebook.

## 💻 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/MikaelRadan/Bankruptcy-Prediction.git
cd Bankruptcy-Prediction

# 2. Install locked dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit Command Center
python -m streamlit run app/App.py
```


## ⚠️ App Limitations

- Sample rows and the Historical Audit tab draw from the original dataset (including rows from the 80% training split), so accurate matches there serve as inspection checks rather than out-of-sample generalization proof.
- Uploaded CSV files with missing features fall back to dataset medians (with an explicit UI warning), which can degrade prediction accuracy.
- Because `class_weight='balanced'` is enabled, model outputs represent relative distress **risk scores** rather than calibrated actuarial probabilities and should only be used as decision support.

## 🛠️ Tech Stack

`Python` • `pandas` • `NumPy` • `scikit-learn` • `Matplotlib` • `Seaborn` • `joblib` • `Streamlit`