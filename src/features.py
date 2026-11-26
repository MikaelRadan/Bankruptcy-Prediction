import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FinancialFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leakage-free financial feature engineering transformer:
    1. Creates domain-specific financial ratios & interaction terms.
    2. Applies signed log1p transform to large-magnitude skewed features (learned on fit).
    3. Optionally drops highly collinear redundant features (learned on fit).
    """

    def __init__(
        self,
        add_domain_features=True,
        apply_log_transform=True,
        log_threshold=100.0,
        drop_high_corr=False,
        corr_threshold=0.95,
    ):
        self.add_domain_features = add_domain_features
        self.apply_log_transform = apply_log_transform
        self.log_threshold = log_threshold
        self.drop_high_corr = drop_high_corr
        self.corr_threshold = corr_threshold

    def _create_domain_features(self, X_df):
        df = X_df.copy()
        eps = 0.01  # Smooth stabilizer to avoid division-by-zero spikes

        if {"Debt ratio %", "Borrowing dependency"}.issubset(df.columns):
            df["FE_Debt_x_Borrowing"] = (
                df["Debt ratio %"] * df["Borrowing dependency"]
            )

        if {"Net Income to Total Assets", "Debt ratio %"}.issubset(df.columns):
            df["FE_Profit_to_Debt"] = (
                df["Net Income to Total Assets"] / (df["Debt ratio %"] + eps)
            )

        if {"Net worth/Assets", "Debt ratio %"}.issubset(df.columns):
            df["FE_NetWorth_to_Debt"] = (
                df["Net worth/Assets"] / (df["Debt ratio %"] + eps)
            )

        roa_cols = [
            "ROA(A) before interest and % after tax",
            "ROA(B) before interest and depreciation after tax",
            "ROA(C) before interest and depreciation before interest",
        ]
        if set(roa_cols).issubset(df.columns):
            df["FE_ROA_Mean"] = df[roa_cols].mean(axis=1)
            df["FE_ROA_Spread"] = df[roa_cols[2]] - df[roa_cols[0]]

        if {"Current Liability to Assets", "Debt ratio %"}.issubset(df.columns):
            df["FE_ShortTerm_Debt_Share"] = (
                df["Current Liability to Assets"] / (df["Debt ratio %"] + eps)
            )

        return df

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X).copy()

        # 1. Detect large-magnitude features strictly on the training fold
        if self.apply_log_transform:
            numeric_max = X_df.max(numeric_only=True)
            self.log_cols_ = numeric_max[numeric_max > self.log_threshold].index.tolist()
        else:
            self.log_cols_ = []

        # Build temporary transformed frame to inspect correlations if needed
        X_temp = self._apply_transforms(X_df)

        # 2. Detect highly collinear columns strictly on the training fold
        if self.drop_high_corr:
            corr_matrix = X_temp.corr().abs()
            upper_tri = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )
            self.drop_cols_ = [
                col for col in upper_tri.columns if any(upper_tri[col] > self.corr_threshold)
            ]
        else:
            self.drop_cols_ = []

        self.feature_names_out_ = np.array(
            [c for c in X_temp.columns if c not in self.drop_cols_]
        )
        return self

    def _apply_transforms(self, X_df):
        df = self._create_domain_features(X_df) if self.add_domain_features else X_df.copy()

        if self.apply_log_transform and self.log_cols_:
            for col in self.log_cols_:
                if col in df.columns:
                    vals = df[col].to_numpy(dtype=float)
                    df[col] = np.sign(vals) * np.log1p(np.abs(vals))

        return df

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        df = self._apply_transforms(X_df)

        if self.drop_cols_:
            df = df.drop(columns=[c for c in self.drop_cols_ if c in df.columns])

        return df

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_