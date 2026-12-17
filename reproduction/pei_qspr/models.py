"""Model adapters and explicit, train-only baseline searches.

AutoGPR is the original GPflow-based ``autogpr`` package, not a replacement
Gaussian process implementation. Baseline grids are specified explicitly for reproducible model comparison.
"""
from __future__ import annotations

import importlib.metadata
import random
from typing import Any

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def _plain(value: Any) -> Any:
    """Convert public parameter/score objects into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if hasattr(value, "numpy"):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _kernel_tree(kernel) -> dict:
    result = {"class": type(kernel).__name__}
    if hasattr(kernel, "kernels"):
        result["components"] = [_kernel_tree(k) for k in kernel.kernels]
    return result


class AutoGPRRegressor:
    """Small sklearn-style adapter for the notebook's exact AutoGPR library.

    Full fits use ``GPRSelectionConfig.get_faster_config`` unchanged except for
    the requested CPU count. Its internal selection uses contiguous folds;
    outer evaluation folds are the caller's responsibility. The package's
    public config has no optimizer iteration budget. Smoke fits therefore
    reduce candidate kernels/scalers and inner folds only.

    ``predict_with_std`` returns the package's latent posterior standard
    deviation from GPflow ``predict_f``. It excludes observation noise.
    """

    def __init__(self, seed: int = 42, smoke: bool = False, jobs: int = 4):
        self.seed = seed
        self.smoke = smoke
        self.jobs = jobs

    def fit(self, X, y):
        # Lazy imports let preprocessing and ordinary baselines run without TF.
        import gpflow
        import psutil
        import tensorflow as tf
        from autogpr.data import TabularData
        from autogpr.model_selection import AutoGPRModel, GPRSelectionConfig

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("AutoGPR expects a 2D X and a matching 1D y.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("AutoGPR inputs must be finite.")
        if len(X) < 10:
            raise ValueError("AutoGPR selection requires at least 10 training rows.")
        random.seed(self.seed)
        np.random.seed(self.seed)
        tf.random.set_seed(self.seed)
        train_data = TabularData.from_numpy(X=X, y=y)
        config = GPRSelectionConfig.get_faster_config(data=train_data)
        physical_cores = psutil.cpu_count(logical=False) or 1
        config.n_jobs = min(max(1, int(self.jobs)), physical_cores)
        if self.smoke:
            config.max_num_of_kernels = 1
            config.kernels_to_exclude = (
                "rbf", "matern32", "matern52", "linear"
            )
            config.scalers_to_use = ("standard",)
            config.num_of_splits = 2
        self.selection_config_ = {
            "factory": "GPRSelectionConfig.get_faster_config",
            "num_of_splits": config.num_of_splits,
            "n_jobs": config.n_jobs,
            "scalers_to_use": list(config.scalers_to_use),
            "max_num_of_kernels": config.max_num_of_kernels,
            "use_products": config.use_products,
            "use_sums": config.use_sums,
            "kernels_to_exclude": list(config.kernels_to_exclude),
            "force_add_white_kernel": config.force_add_white_kernel,
            "white_noise_level": config.white_noise_level,
            "internal_cv": "contiguous folds in autogpr.TabularData.cross_val",
            "optimizer": "GPflow Scipy optimizer, package defaults",
        }
        self.model_, self.selection_scores_ = AutoGPRModel(config=config).fit(
            return_scores=True
        )
        self.n_features_in_ = X.shape[1]
        self.n_train_ = len(X)
        gp = self.model_.models[-1].model
        self.gp_parameters_ = {
            str(k): _plain(v) for k, v in gpflow.utilities.parameter_dict(gp).items()
        }
        return self

    def predict_with_std(self, X):
        from autogpr.data import TabularData

        if not hasattr(self, "model_"):
            raise RuntimeError("Call fit before predicting.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Prediction descriptors do not match the fitted model.")
        if not np.isfinite(X).all():
            raise ValueError("Prediction descriptors must be finite.")
        prediction = self.model_.predict(TabularData.from_numpy(X=X))
        mean = np.asarray(prediction.y, dtype=float).reshape(-1)
        std = np.asarray(prediction.y_std, dtype=float).reshape(-1)
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("AutoGPR returned nonfinite predictions or uncertainty.")
        if np.any(std < 0):
            raise ValueError("AutoGPR returned negative standard deviations.")
        return mean, std

    def predict(self, X):
        from autogpr.data import TabularData

        if not hasattr(self, "model_"):
            raise RuntimeError("Call fit before predicting.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Prediction descriptors do not match the fitted model.")
        if not np.isfinite(X).all():
            raise ValueError("Prediction descriptors must be finite.")
        # AutoGPR computes SD even when only a mean is requested. Roundoff can
        # produce a tiny negative latent variance and NaN after its square root.
        # That does not invalidate a finite mean, e.g. for Kernel SHAP inputs.
        # Interval requests still go through strict predict_with_std validation.
        with np.errstate(invalid="ignore"):
            prediction = self.model_.predict(TabularData.from_numpy(X=X))
        mean = np.asarray(prediction.y, dtype=float).reshape(-1)
        if len(mean) != len(X) or not np.isfinite(mean).all():
            raise ValueError("AutoGPR returned invalid mean predictions.")
        return mean

    def describe(self):
        """Return fitted kernel, scaler values, parameters and selection scores."""
        if not hasattr(self, "model_"):
            return {"estimator": "AutoGPR", "fitted": False, "smoke": self.smoke}
        scaler_details = []
        for scaler in self.model_.models[:-1]:
            entry = {"type": type(scaler).__name__}
            for key in ("mean_value", "std_value", "min_value", "scaling_value"):
                if hasattr(scaler, key):
                    entry[key] = _plain(getattr(scaler, key))
            scaler_details.append(entry)
        kernel = self.model_.models[-1].kernel
        return _plain({
            "estimator": "AutoGPR",
            "library_version": importlib.metadata.version("autogpr"),
            "fitted": True,
            "seed": self.seed,
            "smoke": self.smoke,
            "n_train": self.n_train_,
            "n_features": self.n_features_in_,
            "selection_config": self.selection_config_,
            "selected_kernel_class": type(kernel).__name__,
            "selected_kernel": _kernel_tree(kernel),
            "scalers": scaler_details,
            "gpflow_parameters": self.gp_parameters_,
            "internal_selection_scores": dict(zip(
                ("R2", "negative_SSE_upstream_NegMSEMetric", "negative_mean_latent_std"),
                self.selection_scores_,
            )),
            "uncertainty": "latent function SD from GPflow predict_f; excludes observation noise",
        })


def _name(name: str) -> str:
    aliases = {"knn": "KNN", "lasso": "Lasso", "svr": "SVR",
               "mlp": "MLP", "xgboost": "XGBoost", "xgb": "XGBoost"}
    try:
        return aliases[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown baseline {name!r}; choose {list(aliases)}") from exc


def make_baseline(name: str, cfg: dict):
    """Create an unfitted baseline; scaling is fitted inside each search fold."""
    name = _name(name)
    seed = int(cfg.get("seed", 42))
    if name == "XGBoost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=int(cfg.get("xgb_estimators", 500)), max_depth=4,
            learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.0, reg_lambda=1.0, objective="reg:squarederror",
            random_state=seed, n_jobs=int(cfg.get("jobs", 4)),
        )
    estimators = {
        "Lasso": Lasso(max_iter=20000, random_state=seed),
        "KNN": KNeighborsRegressor(),
        "SVR": SVR(kernel="rbf"),
        "MLP": MLPRegressor(
            solver="adam", max_iter=2000, random_state=seed,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=30,
        ),
    }
    pipeline = Pipeline([("scale", StandardScaler()), ("model", estimators[name])])
    if name == "MLP":
        # Fit target scaling inside each GridSearchCV training fold as well.
        # Predictions are inverse transformed to the original Celsius units.
        return TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())
    return pipeline


def baseline_grid(name: str, smoke: bool = False) -> dict:
    """Explicit training-only tuning grids for the model comparison."""
    name = _name(name)
    grids = {
        "Lasso": {"model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0]},
        "KNN": {"model__n_neighbors": [3, 5, 9, 15],
                "model__weights": ["uniform", "distance"], "model__p": [1, 2]},
        "SVR": {"model__C": [10.0, 100.0, 1000.0],
                "model__epsilon": [1.0, 5.0], "model__gamma": ["scale", 0.01, 0.1]},
        "MLP": {"regressor__model__hidden_layer_sizes": [(50,), (100,)],
                "regressor__model__alpha": [0.0001, 0.01]},
        "XGBoost": {},
    }
    grid = grids[name]
    return {key: [values[0]] for key, values in grid.items()} if smoke else grid


def fit_baseline(name: str, X, y, cfg: dict):
    """Fit only supplied training rows, returning estimator and search record.

    Search scores are inner-CV tuning scores, not outer validation estimates.
    The caller must perform feature selection before this function without
    exposing its outer validation/test outcomes.
    """
    name = _name(name)
    estimator = make_baseline(name, cfg)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    grid = baseline_grid(name, bool(cfg.get("smoke", False)))
    if name == "XGBoost":
        estimator.fit(X, y)
        return estimator, {
            "model": name, "tuning": "none; fixed notebook hyperparameters",
            "parameters": _plain(estimator.get_params()),
        }
    folds = int(cfg.get("inner_folds", 3))
    if folds < 2 or folds > len(X):
        raise ValueError("inner_folds must be between 2 and number of training rows.")
    search = GridSearchCV(
        estimator=estimator, param_grid=grid, scoring="neg_mean_absolute_error",
        cv=KFold(n_splits=folds, shuffle=True, random_state=int(cfg.get("seed", 42))),
        n_jobs=int(cfg.get("jobs", 4)), refit=True, error_score="raise",
        return_train_score=False,
    )
    search.fit(X, y)
    info = {
        "model": name,
        "tuning": "training-only GridSearchCV",
        "scoring": "neg_mean_absolute_error",
        "inner_folds": folds,
        "grid": grid,
        "n_candidates": len(ParameterGrid(grid)),
        "best_parameters": search.best_params_,
        "best_inner_cv_MAE": -search.best_score_,
        "candidate_parameters": search.cv_results_["params"],
        "candidate_mean_inner_cv_MAE": -search.cv_results_["mean_test_score"],
        "candidate_std_inner_cv_MAE": search.cv_results_["std_test_score"],
    }
    if name == "MLP":
        fitted = search.best_estimator_
        mlp = fitted.regressor_.named_steps["model"]
        info["optimization"] = {
            "solver": mlp.solver,
            "target_scaling": "StandardScaler fitted inside each inner training fold; inverse predictions in Celsius",
            "refit_target_mean_C": fitted.transformer_.mean_,
            "refit_target_scale_C": fitted.transformer_.scale_,
            "early_stopping": mlp.early_stopping,
            "validation_fraction": mlp.validation_fraction,
            "n_iter_no_change": mlp.n_iter_no_change,
            "max_iter": mlp.max_iter,
            "refit_epochs": int(mlp.n_iter_),
            "refit_training_loss_scaled_target": float(mlp.loss_),
            "refit_best_internal_early_stopping_validation_R2": mlp.best_validation_score_,
            "stopping_status": ("early_stopping_before_iteration_limit"
                                if mlp.n_iter_ < mlp.max_iter else "iteration_limit_reached"),
            "internal_validation_score_is_tuning_diagnostic": True,
        }
    return search.best_estimator_, _plain(info)
