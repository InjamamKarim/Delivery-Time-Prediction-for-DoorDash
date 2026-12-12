"""Scikit-learn modeling pipelines, Model A (Spline+Ridge/Poisson), Model B (HistGBR), and CQR."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import PoissonRegressor, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src.config import RANDOM_STATE
from src.features import DeliveryFeatureEngineer, get_feature_columns

BINARY_NUMERIC_COLS = {
    "is_weekend",
    "is_lunch_peak",
    "is_dinner_peak",
    "is_bad_weather",
    "weather_is_missing",
    "courier_trips_is_missing",
}


def build_preprocessor(
    feature_groups: Optional[List[str]] = None,
    use_splines: bool = False,
    n_knots: int = 6,
) -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer with train-only imputation and encoding."""
    num_cols, cat_cols = get_feature_columns(feature_groups)
    cont_cols = [c for c in num_cols if c not in BINARY_NUMERIC_COLS]
    bin_cols = [c for c in num_cols if c in BINARY_NUMERIC_COLS]

    if use_splines:
        # Jointly impute all numeric columns on train only, then expand continuous splines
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
                ("imputer", IterativeImputer(random_state=RANDOM_STATE, max_iter=30, tol=1e-2, n_nearest_features=8)),
                ("splitter", ColumnTransformer(post_num_transformers, remainder="drop")),
            ]
        )
    else:
        num_pipe = Pipeline(
            [
                ("imputer", IterativeImputer(random_state=RANDOM_STATE, max_iter=30, tol=1e-2, n_nearest_features=8)),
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

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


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
    """Quantile HistGBR ensemble with Conformalized Quantile Regression (CQR) calibration."""

    def __init__(
        self,
        quantiles: Tuple[float, ...] = (0.1, 0.5, 0.8, 0.9),
        model_params: Optional[Dict[str, Any]] = None,
        feature_groups: Optional[List[str]] = None,
    ) -> None:
        self.quantiles = quantiles
        self.model_params = dict(model_params or {})
        self.feature_groups = feature_groups
        self.models_: Dict[float, Pipeline] = {}
        self.cqr_adjustment_: float = 0.0

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series | np.ndarray) -> "ConformalQuantilePredictor":
        """Fit independent quantile HistGradientBoostingRegressor pipelines on training data."""
        params = {
            k: v
            for k, v in self.model_params.items()
            if k in {"learning_rate", "max_depth", "min_samples_leaf", "l2_regularization", "max_iter", "random_state"}
        }
        for tau in self.quantiles:
            pipe = build_boosting_pipeline(
                feature_groups=self.feature_groups,
                loss="quantile",
                quantile=tau,
                **params,
            )
            pipe.fit(X_train, np.asarray(y_train, dtype=float))
            self.models_[float(tau)] = pipe
        return self

    def calibrate_cqr(
        self,
        X_cal: pd.DataFrame,
        y_cal: pd.Series | np.ndarray,
        alpha: float = 0.2,
    ) -> float:
        """Compute finite-sample conformalized quantile adjustment q_hat for [0.1, 0.9] interval."""
        if 0.1 not in self.models_ or 0.9 not in self.models_:
            raise KeyError("Both 0.1 and 0.9 quantile models must be fitted before CQR calibration.")
        q_lo = self.models_[0.1].predict(X_cal)
        q_hi = self.models_[0.9].predict(X_cal)
        y_arr = np.asarray(y_cal, dtype=float)
        scores = np.maximum(q_lo - y_arr, y_arr - q_hi)
        n = len(scores)
        level = min(1.0, ((1.0 - alpha) * (n + 1)) / n)
        self.cqr_adjustment_ = float(np.quantile(scores, level, method="higher"))
        return self.cqr_adjustment_

    def predict_quantiles(self, X: pd.DataFrame, apply_cqr: bool = True) -> pd.DataFrame:
        """Predict raw quantiles and optionally CQR-calibrated 80% interval bounds."""
        out: Dict[str, np.ndarray] = {}
        for tau, pipe in sorted(self.models_.items()):
            out[f"q_{tau:.1f}"] = np.maximum(pipe.predict(X), 1e-3)
        df = pd.DataFrame(out, index=X.index)

        # Enforce monotonicity across predicted quantiles
        q_cols = [f"q_{tau:.1f}" for tau in sorted(self.models_.keys())]
        sorted_vals = np.sort(df[q_cols].to_numpy(), axis=1)
        df[q_cols] = sorted_vals

        if "q_0.1" in df.columns and "q_0.9" in df.columns:
            adj = self.cqr_adjustment_ if apply_cqr else 0.0
            df["pi80_low_raw"] = df["q_0.1"]
            df["pi80_high_raw"] = df["q_0.9"]
            df["pi80_low_cqr"] = np.maximum(df["q_0.1"] - adj, 1e-3)
            df["pi80_high_cqr"] = np.maximum(df["q_0.9"] + adj, df["pi80_low_cqr"])
        return df
