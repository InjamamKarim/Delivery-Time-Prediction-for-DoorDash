"""Scikit-learn modeling pipelines: Tiered Physics-Linear, Spline, HistGBR, Hybrid, and Mondrian CQR."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, PoissonRegressor, QuantileRegressor, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src.config import ADVERSE_WEATHER_VALUES, RANDOM_STATE
from src.features import (
    DeliveryFeatureEngineer,
    PHYSICS_STRUCTURED_COLS,
    get_feature_columns,
)

BINARY_NUMERIC_COLS = {
    "is_weekend",
    "is_lunch_peak",
    "is_dinner_peak",
    "is_peak",
    "is_bad_weather",
    "is_rain_prob",
    "is_heavy_rain_prob",
    "weather_is_missing",
    "courier_trips_is_missing",
}


def weather_regime_grouper(df: pd.DataFrame) -> np.ndarray:
    """Partition orders into clear/cloudy vs adverse/missing weather for Mondrian CQR."""
    w = df["weather"]
    is_adverse = w.isna() | w.astype(str).isin(ADVERSE_WEATHER_VALUES)
    return np.where(is_adverse, "adverse_or_missing", "clear_or_cloudy")


def build_preprocessor(
    feature_groups: Optional[List[str]] = None,
    use_splines: bool = False,
    n_knots: int = 6,
) -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer with train-only MCAR median imputation and encoding.

    Note: Little's MCAR test confirms missingness in courier_trips_completed (4.1%) and weather
    (2.85%) is MCAR (p=0.9435). Deterministic median imputation avoids IterativeImputer convergence
    overhead while keeping inference sub-millisecond and strictly train-fold fitted.
    """
    num_cols, cat_cols = get_feature_columns(feature_groups)
    cont_cols = [c for c in num_cols if c not in BINARY_NUMERIC_COLS]
    bin_cols = [c for c in num_cols if c in BINARY_NUMERIC_COLS]

    if use_splines:
        cont_indices = [num_cols.index(c) for c in cont_cols]
        bin_indices = [num_cols.index(c) for c in bin_cols]
        post_num_transformers = []
        if cont_indices:
            post_num_transformers.append(
                (
                    "splines",
                    Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            ("spline", SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)),
                        ]
                    ),
                    cont_indices,
                )
            )
        if bin_indices:
            post_num_transformers.append(("binary", "passthrough", bin_indices))
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("splitter", ColumnTransformer(post_num_transformers, remainder="drop")),
            ]
        )
    else:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

    transformers = [("num", num_pipe, num_cols)]
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_physics_structured_preprocessor(
    scale: bool = True,
) -> ColumnTransformer:
    """Build a compact, zero-collinearity preprocessor on the 29 domain-physics terms."""
    steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[("physics", Pipeline(steps), list(PHYSICS_STRUCTURED_COLS))],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_physics_huber_pipeline(
    alpha: float = 1.0,
    epsilon: float = 1.35,
    max_iter: int = 1000,
) -> Pipeline:
    """Tier 1A Champion: Domain-structured Physics + HuberRegressor (robust to 0.6% tail shocks)."""
    return Pipeline(
        [
            ("features", DeliveryFeatureEngineer()),
            ("prep", build_physics_structured_preprocessor(scale=True)),
            ("model", HuberRegressor(alpha=alpha, epsilon=epsilon, max_iter=max_iter)),
        ]
    )


def build_physics_quantile_pipeline(
    quantile: float = 0.5,
    alpha: float = 1e-4,
) -> Pipeline:
    """Tier 1B: Exact L1/Quantile domain-structured physics linear model (HiGHS LP solver)."""
    return Pipeline(
        [
            ("features", DeliveryFeatureEngineer()),
            ("prep", build_physics_structured_preprocessor(scale=False)),
            ("model", QuantileRegressor(quantile=float(quantile), alpha=alpha, solver="highs")),
        ]
    )


def build_spline_ridge_pipeline(
    feature_groups: Optional[List[str]] = None,
    alphas: Optional[np.ndarray] = None,
) -> Pipeline:
    """Model A1: Physics & temporal features -> SplineTransformer + RidgeCV."""
    alpha_grid = alphas if alphas is not None else np.logspace(-2, 4, 25)
    return Pipeline(
        [
            ("features", DeliveryFeatureEngineer()),
            ("prep", build_preprocessor(feature_groups=feature_groups, use_splines=True)),
            ("model", RidgeCV(alphas=alpha_grid)),
        ]
    )


def build_spline_poisson_pipeline(
    feature_groups: Optional[List[str]] = None,
    alpha: float = 0.5,
) -> Pipeline:
    """Model A2: Physics & temporal features -> SplineTransformer + PoissonRegressor (log link)."""
    return Pipeline(
        [
            ("features", DeliveryFeatureEngineer()),
            ("prep", build_preprocessor(feature_groups=feature_groups, use_splines=True)),
            ("model", PoissonRegressor(alpha=alpha, max_iter=1500)),
        ]
    )


def build_boosting_pipeline(
    feature_groups: Optional[List[str]] = None,
    loss: str = "absolute_error",
    quantile: Optional[float] = None,
    learning_rate: float = 0.05,
    max_depth: Optional[int] = 5,
    min_samples_leaf: int = 50,
    l2_regularization: float = 0.1,
    max_iter: int = 350,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Model B: Physics & temporal features -> ColumnTransformer -> HistGradientBoostingRegressor."""
    model_kwargs: Dict[str, Any] = {
        "loss": loss,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "l2_regularization": l2_regularization,
        "max_iter": max_iter,
        "random_state": random_state,
    }
    if loss == "quantile":
        if quantile is None:
            raise ValueError("quantile must be provided when loss='quantile'.")
        model_kwargs["quantile"] = float(quantile)

    return Pipeline(
        [
            ("features", DeliveryFeatureEngineer()),
            ("prep", build_preprocessor(feature_groups=feature_groups, use_splines=False)),
            ("model", HistGradientBoostingRegressor(**model_kwargs)),
        ]
    )


class HybridPhysicsResidualRegressor(BaseEstimator, RegressorMixin):
    """Tier 3: Interpretable Physics-Huber backbone + bounded L1 HistGBR residual correction.

    Combines exact linear extrapolation safety in tail regimes with non-parametric residual
    learning for higher-order feature interactions.
    """

    def __init__(
        self,
        huber_alpha: float = 1.0,
        huber_epsilon: float = 1.35,
        res_max_depth: int = 3,
        res_min_samples_leaf: int = 40,
        res_learning_rate: float = 0.03,
        res_max_iter: int = 180,
        res_l2_regularization: float = 1.0,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.huber_alpha = huber_alpha
        self.huber_epsilon = huber_epsilon
        self.res_max_depth = res_max_depth
        self.res_min_samples_leaf = res_min_samples_leaf
        self.res_learning_rate = res_learning_rate
        self.res_max_iter = res_max_iter
        self.res_l2_regularization = res_l2_regularization
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "HybridPhysicsResidualRegressor":
        y_arr = np.asarray(y, dtype=float)
        self.backbone_ = build_physics_huber_pipeline(
            alpha=self.huber_alpha,
            epsilon=self.huber_epsilon,
        )
        self.backbone_.fit(X, y_arr)
        backbone_pred = self.backbone_.predict(X)
        residuals = y_arr - backbone_pred

        self.residual_model_ = build_boosting_pipeline(
            loss="absolute_error",
            learning_rate=self.res_learning_rate,
            max_depth=self.res_max_depth,
            min_samples_leaf=self.res_min_samples_leaf,
            l2_regularization=self.res_l2_regularization,
            max_iter=self.res_max_iter,
            random_state=self.random_state,
        )
        self.residual_model_.fit(X, residuals)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        base = self.backbone_.predict(X)
        corr = self.residual_model_.predict(X)
        return np.maximum(base + corr, 1e-3)


def build_hybrid_physics_gbdt_pipeline(**kwargs: Any) -> HybridPhysicsResidualRegressor:
    """Convenience builder for Tier 3 Hybrid Physics-Huber + Residual HistGBR regressor."""
    return HybridPhysicsResidualRegressor(**kwargs)


def get_transformed_feature_names(pipeline: Pipeline, sample_X: pd.DataFrame) -> List[str]:
    """Extract readable column names after FeatureEngineer + ColumnTransformer."""
    feat_df = pipeline.named_steps["features"].transform(sample_X.iloc[:5])
    prep = pipeline.named_steps["prep"]
    try:
        return [str(x) for x in prep.get_feature_names_out()]
    except Exception:
        n_out = prep.transform(feat_df).shape[1]
        return [f"feature_{i}" for i in range(n_out)]


class ConformalQuantilePredictor:
    """Quantile ensemble with Marginal CQR and Mondrian (Group-Conditional) CQR calibration.

    Supports both Tier 1 (`backend='linear_quantile'`) and Tier 2 (`backend='histgbr'`) learners.
    """

    def __init__(
        self,
        quantiles: Tuple[float, ...] = (0.1, 0.5, 0.8, 0.9),
        model_params: Optional[Dict[str, Any]] = None,
        feature_groups: Optional[List[str]] = None,
        backend: str = "histgbr",
        group_fn: Callable[[pd.DataFrame], np.ndarray] = weather_regime_grouper,
    ) -> None:
        if backend not in {"histgbr", "linear_quantile"}:
            raise ValueError(f"Unsupported CQR backend '{backend}'.")
        self.quantiles = quantiles
        self.model_params = dict(model_params or {})
        self.feature_groups = feature_groups
        self.backend = backend
        self.group_fn = group_fn
        self.models_: Dict[float, Pipeline] = {}
        self.cqr_adjustment_: float = 0.0
        self.mondrian_adjustments_: Dict[str, float] = {}

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series | np.ndarray) -> "ConformalQuantilePredictor":
        """Fit independent quantile pipelines on training data."""
        y_arr = np.asarray(y_train, dtype=float)
        if self.backend == "linear_quantile":
            alpha_reg = float(self.model_params.get("alpha", 1e-4))
            for tau in self.quantiles:
                pipe = build_physics_quantile_pipeline(quantile=tau, alpha=alpha_reg)
                pipe.fit(X_train, y_arr)
                self.models_[float(tau)] = pipe
        else:
            params = {
                k: v
                for k, v in self.model_params.items()
                if k
                in {
                    "learning_rate",
                    "max_depth",
                    "min_samples_leaf",
                    "l2_regularization",
                    "max_iter",
                    "random_state",
                }
            }
            for tau in self.quantiles:
                pipe = build_boosting_pipeline(
                    feature_groups=self.feature_groups,
                    loss="quantile",
                    quantile=tau,
                    **params,
                )
                pipe.fit(X_train, y_arr)
                self.models_[float(tau)] = pipe
        return self

    @staticmethod
    def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            return 0.0
        level = min(1.0, ((1.0 - alpha) * (n + 1)) / n)
        return float(np.quantile(scores, level, method="higher"))

    def calibrate_cqr(
        self,
        X_cal: pd.DataFrame,
        y_cal: pd.Series | np.ndarray,
        alpha: float = 0.2,
    ) -> float:
        """Compute marginal finite-sample conformalized quantile adjustment q_hat for [0.1, 0.9]."""
        if 0.1 not in self.models_ or 0.9 not in self.models_:
            raise KeyError("Both 0.1 and 0.9 quantile models must be fitted before CQR calibration.")
        q_lo = self.models_[0.1].predict(X_cal)
        q_hi = self.models_[0.9].predict(X_cal)
        y_arr = np.asarray(y_cal, dtype=float)
        scores = np.maximum(q_lo - y_arr, y_arr - q_hi)
        self.cqr_adjustment_ = self._finite_sample_quantile(scores, alpha=alpha)
        return self.cqr_adjustment_

    def calibrate_mondrian_cqr(
        self,
        X_cal: pd.DataFrame,
        y_cal: pd.Series | np.ndarray,
        alpha: float = 0.2,
    ) -> Dict[str, float]:
        """Compute group-conditional (Mondrian) CQR adjustments guaranteeing subgroup coverage."""
        if 0.1 not in self.models_ or 0.9 not in self.models_:
            raise KeyError("Both 0.1 and 0.9 quantile models must be fitted before CQR calibration.")
        q_lo = self.models_[0.1].predict(X_cal)
        q_hi = self.models_[0.9].predict(X_cal)
        y_arr = np.asarray(y_cal, dtype=float)
        scores = np.maximum(q_lo - y_arr, y_arr - q_hi)
        self.cqr_adjustment_ = self._finite_sample_quantile(scores, alpha=alpha)

        groups = self.group_fn(X_cal)
        adjustments: Dict[str, float] = {}
        for g in np.unique(groups):
            mask = groups == g
            adjustments[str(g)] = self._finite_sample_quantile(scores[mask], alpha=alpha)
        self.mondrian_adjustments_ = adjustments
        return adjustments

    @staticmethod
    def _q_col_name(tau: float) -> str:
        # Preserve backward-compatible q_0.1, q_0.5, q_0.8, q_0.9 while supporting 2-decimal taus (q_0.75)
        if abs(tau * 10 - round(tau * 10)) < 1e-9:
            return f"q_{tau:.1f}"
        return f"q_{tau:.2f}"

    def predict_quantiles(self, X: pd.DataFrame, apply_cqr: bool = True) -> pd.DataFrame:
        """Predict raw quantiles, marginal CQR bounds, and Mondrian CQR bounds (if calibrated)."""
        out: Dict[str, np.ndarray] = {}
        sorted_taus = sorted(self.models_.keys())
        q_cols = [self._q_col_name(tau) for tau in sorted_taus]
        for tau, col in zip(sorted_taus, q_cols):
            out[col] = np.maximum(self.models_[tau].predict(X), 1e-3)
        df = pd.DataFrame(out, index=X.index)

        # Enforce non-crossing monotonicity across predicted quantiles
        df[q_cols] = np.sort(df[q_cols].to_numpy(), axis=1)

        if "q_0.1" in df.columns and "q_0.9" in df.columns:
            adj = self.cqr_adjustment_ if apply_cqr else 0.0
            df["pi80_low_raw"] = df["q_0.1"]
            df["pi80_high_raw"] = df["q_0.9"]
            df["pi80_low_cqr"] = np.maximum(df["q_0.1"] - adj, 1e-3)
            df["pi80_high_cqr"] = np.maximum(df["q_0.9"] + adj, df["pi80_low_cqr"])

            if self.mondrian_adjustments_ and apply_cqr:
                groups = self.group_fn(X)
                m_adj = np.array(
                    [self.mondrian_adjustments_.get(str(g), self.cqr_adjustment_) for g in groups],
                    dtype=float,
                )
                df["pi80_low_mondrian"] = np.maximum(df["q_0.1"].to_numpy() - m_adj, 1e-3)
                df["pi80_high_mondrian"] = np.maximum(
                    df["q_0.9"].to_numpy() + m_adj, df["pi80_low_mondrian"].to_numpy()
                )
        return df
