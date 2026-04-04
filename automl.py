"""
TabPFN AutoML System - Core Engine
Automatic tabular ML with TabPFN, ensemble fallback, and SHAP interpretability
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                              mean_squared_error, r2_score, classification_report)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import shap
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

try:
    from tabpfn import TabPFNClassifier
    TABPFN_AVAILABLE = True
except ImportError:
    TABPFN_AVAILABLE = False
    print("TabPFN not installed. Using fallback ensemble.")


class AutoMLEngine:
    """
    Automatic ML pipeline using TabPFN as primary model
    with scikit-learn ensemble fallback for large datasets.
    """

    TABPFN_MAX_ROWS = 3000
    TABPFN_MAX_FEATURES = 100

    def __init__(self, task: str = "classification", n_ensemble_configs: int = 32):
        """
        Args:
            task: 'classification' or 'regression'
            n_ensemble_configs: TabPFN ensemble configurations (higher = better, slower)
        """
        assert task in ("classification", "regression"), "task must be 'classification' or 'regression'"
        self.task = task
        self.n_ensemble_configs = n_ensemble_configs
        self.model = None
        self.model_type = None
        self.label_encoder = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.explainer = None
        self.is_fitted = False

    def _select_model(self, X):
        """Select TabPFN or fallback based on dataset size."""
        n, f = X.shape
        use_tabpfn = (
            TABPFN_AVAILABLE
            and self.task == "classification"
            and n <= self.TABPFN_MAX_ROWS
            and f <= self.TABPFN_MAX_FEATURES
        )
        if use_tabpfn:
            self.model_type = "tabpfn"
            return TabPFNClassifier(
                device="cpu",
                N_ensemble_configurations=self.n_ensemble_configs
            )
        else:
            self.model_type = "ensemble_fallback"
            print(f"Using fallback: n={n}, features={f}, tabpfn_available={TABPFN_AVAILABLE}")
            return GradientBoostingClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                subsample=0.8, random_state=42
            )

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit AutoML pipeline."""
        self.feature_names = list(X.columns)

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Encode target for classification
        if self.task == "classification" and y.dtype == object:
            self.label_encoder = LabelEncoder()
            y_enc = self.label_encoder.fit_transform(y)
        else:
            y_enc = y.values

        self.model = self._select_model(X)
        self.model.fit(X_scaled, y_enc)
        self.is_fitted = True

        # Build SHAP explainer
        self._build_explainer(X_scaled)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        X_scaled = self.scaler.transform(X[self.feature_names])
        preds = self.model.predict(X_scaled)
        if self.label_encoder is not None:
            preds = self.label_encoder.inverse_transform(preds)
        return preds

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("Model does not support predict_proba")
        X_scaled = self.scaler.transform(X[self.feature_names])
        return self.model.predict_proba(X_scaled)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Compute evaluation metrics."""
        self._check_fitted()
        preds = self.predict(X)

        if self.task == "classification":
            metrics = {
                "accuracy": accuracy_score(y, preds),
                "f1_macro": f1_score(y, preds, average="macro", zero_division=0),
                "classification_report": classification_report(y, preds),
            }
            if len(np.unique(y)) == 2:
                proba = self.predict_proba(X)[:, 1]
                metrics["roc_auc"] = roc_auc_score(y, proba)
        else:
            metrics = {
                "rmse": np.sqrt(mean_squared_error(y, preds)),
                "r2": r2_score(y, preds),
            }
        return metrics

    def cross_validate(self, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> dict:
        """Run stratified k-fold cross-validation."""
        X_scaled = self.scaler.fit_transform(X)
        if self.label_encoder:
            y_enc = self.label_encoder.fit_transform(y)
        else:
            y_enc = y.values

        scoring = "roc_auc" if self.task == "classification" else "r2"
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        scores = cross_val_score(self.model, X_scaled, y_enc, cv=skf, scoring=scoring, n_jobs=-1)
        return {
            "cv_scores": scores.tolist(),
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "scoring": scoring,
        }

    # ─── SHAP ─────────────────────────────────────────────────────────────────
    def _build_explainer(self, X_train_scaled):
        """Build SHAP TreeExplainer or KernelExplainer."""
        try:
            if self.model_type == "tabpfn":
                # Use KernelExplainer for TabPFN (model-agnostic)
                background = shap.kmeans(X_train_scaled, 50)
                self.explainer = shap.KernelExplainer(
                    self.model.predict_proba, background
                )
            else:
                self.explainer = shap.TreeExplainer(self.model)
        except Exception as e:
            print(f"SHAP explainer init failed: {e}")
            self.explainer = None

    def explain(self, X: pd.DataFrame, max_samples: int = 100) -> dict:
        """Return SHAP values and feature importance."""
        if self.explainer is None:
            return {"error": "SHAP explainer not available"}

        X_sample = X[self.feature_names].iloc[:max_samples]
        X_scaled = self.scaler.transform(X_sample)

        shap_values = self.explainer.shap_values(X_scaled)

        # Handle multi-class (list of arrays)
        if isinstance(shap_values, list):
            importance = np.abs(shap_values[1]).mean(axis=0)
        else:
            importance = np.abs(shap_values).mean(axis=0)

        feature_importance = dict(zip(self.feature_names, importance.tolist()))
        feature_importance_sorted = dict(
            sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        )
        return {
            "feature_importance": feature_importance_sorted,
            "top_5_features": list(feature_importance_sorted.keys())[:5],
        }

    # ─── Persistence ──────────────────────────────────────────────────────────
    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "scaler": self.scaler,
            "label_encoder": self.label_encoder,
            "feature_names": self.feature_names,
            "task": self.task,
            "model_type": self.model_type,
        }, os.path.join(path, "automl_model.pkl"))
        print(f"Model saved to {path}")

    def load(self, path: str):
        data = joblib.load(os.path.join(path, "automl_model.pkl"))
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.label_encoder = data["label_encoder"]
        self.feature_names = data["feature_names"]
        self.task = data["task"]
        self.model_type = data["model_type"]
        self.is_fitted = True
        return self

    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call .fit() first.")
