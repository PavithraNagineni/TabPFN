"""
TabPFN AutoML - Data Preprocessing
Auto-detects types, handles missing values, encodes categoricals
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from typing import Tuple, Optional


class TabularPreprocessor:
    """
    Automatic tabular preprocessor:
    - Infers column types
    - Imputes missing values (median for numerical, mode for categorical)
    - Encodes categorical features (label encoding)
    - Drops high-cardinality / near-constant features
    """

    HIGH_CARDINALITY_THRESHOLD = 50  # drop cols with > N unique values
    NEAR_CONSTANT_THRESHOLD = 0.99   # drop cols where one value has ≥ 99% frequency

    def __init__(self):
        self.num_cols = []
        self.cat_cols = []
        self.drop_cols = []
        self.impute_values = {}
        self.label_encoders = {}
        self.fitted = False

    def fit_transform(self, df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
        y = df[target_col].copy()
        X = df.drop(columns=[target_col])
        X = self._fit(X)
        return X, y

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.drop(columns=[c for c in self.drop_cols if c in df.columns], errors="ignore")
        df = self._impute(df, fit=False)
        df = self._encode(df, fit=False)
        # Ensure column alignment
        for col in self.num_cols + self.cat_cols:
            if col not in df.columns:
                df[col] = 0
        return df[self.num_cols + self.cat_cols]

    def _fit(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        self._infer_types(X)
        self._detect_drop_cols(X)
        X = X.drop(columns=self.drop_cols, errors="ignore")
        self.num_cols = [c for c in self.num_cols if c not in self.drop_cols]
        self.cat_cols = [c for c in self.cat_cols if c not in self.drop_cols]
        X = self._impute(X, fit=True)
        X = self._encode(X, fit=True)
        self.fitted = True
        return X

    def _infer_types(self, X: pd.DataFrame):
        self.num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    def _detect_drop_cols(self, X: pd.DataFrame):
        drops = []
        for col in X.columns:
            n_unique = X[col].nunique()
            # High cardinality categorical
            if col in self.cat_cols and n_unique > self.HIGH_CARDINALITY_THRESHOLD:
                drops.append(col)
                continue
            # Near constant
            if n_unique > 0:
                top_freq = X[col].value_counts(normalize=True).iloc[0]
                if top_freq >= self.NEAR_CONSTANT_THRESHOLD:
                    drops.append(col)
        self.drop_cols = drops
        if drops:
            print(f"Dropping {len(drops)} low-info columns: {drops}")

    def _impute(self, X: pd.DataFrame, fit: bool) -> pd.DataFrame:
        X = X.copy()
        for col in self.num_cols:
            if col not in X.columns:
                continue
            if fit:
                self.impute_values[col] = X[col].median()
            X[col] = X[col].fillna(self.impute_values.get(col, 0))

        for col in self.cat_cols:
            if col not in X.columns:
                continue
            if fit:
                mode = X[col].mode()
                self.impute_values[col] = mode.iloc[0] if len(mode) > 0 else "Unknown"
            X[col] = X[col].fillna(self.impute_values.get(col, "Unknown"))
        return X

    def _encode(self, X: pd.DataFrame, fit: bool) -> pd.DataFrame:
        X = X.copy()
        for col in self.cat_cols:
            if col not in X.columns:
                continue
            if fit:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le:
                    known = set(le.classes_)
                    X[col] = X[col].astype(str).apply(
                        lambda v: le.transform([v])[0] if v in known else -1
                    )
        return X

    def summary(self) -> dict:
        return {
            "numerical_features": len(self.num_cols),
            "categorical_features": len(self.cat_cols),
            "dropped_features": len(self.drop_cols),
            "total_features": len(self.num_cols) + len(self.cat_cols),
        }
