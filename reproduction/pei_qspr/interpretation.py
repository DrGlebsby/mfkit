"""Interpretation of a fitted homopolymer model and selected descriptors.

The DML analysis reproduces notebook cell 54: one continuous treatment at a
time, all other selected descriptors as controls, median imputation, random
forest nuisance regressors and a constant linear final treatment effect.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)


def _output_paths(out: Path) -> tuple[Path, Path]:
    tables, figures = Path(out) / "tables", Path(out) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return tables, figures


def _scalar(value: Any) -> float:
    array = np.asarray(value, dtype=float)
    if array.size != 1:
        raise ValueError(f"Expected a scalar treatment effect, got {array.shape}")
    return float(array.reshape(-1)[0])


def run_causal(X: pd.DataFrame, y: pd.Series, out: Path, cfg: dict) -> None:
    """Estimate observational DML point effects.

    The supplied rows define the analysis population (all of
    Dataset 1). Five-fold cross-fitting applies to nuisance functions, not to
    the descriptor selection that precedes this separate descriptive analysis.
    Imputation follows the notebook and is fitted once on this population.
    Feature SD uses ddof=1.
    """
    from econml.dml import LinearDML
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer

    tables, figures = _output_paths(out)
    if not X.index.equals(y.index):
        raise ValueError("DML feature and target indices must match in order")
    if not X.columns.is_unique or X.shape[1] < 2:
        raise ValueError("DML needs at least two uniquely named descriptors")
    target = y.to_numpy(dtype=float)
    keep = np.isfinite(target)
    raw = X.loc[keep].astype(float).replace([np.inf, -np.inf], np.nan)
    target = target[keep]
    if raw.isna().all().any():
        names = raw.columns[raw.isna().all()].tolist()
        raise ValueError(f"DML cannot median-impute entirely missing columns: {names}")
    folds = int(cfg.get("dml_folds", 5))
    if folds < 2 or len(raw) < folds:
        raise ValueError("DML requires at least two folds and one row per fold")
    imputer = SimpleImputer(strategy="median")
    data = pd.DataFrame(
        imputer.fit_transform(raw), index=raw.index, columns=raw.columns
    )
    pd.DataFrame({"feature": raw.columns, "median": imputer.statistics_}).to_csv(
        tables / "causal_imputation.csv", index=False
    )
    seed = int(cfg.get("seed", 42))
    rf_kwargs = dict(
        n_estimators=int(cfg.get("dml_trees", 500)),
        min_samples_leaf=5,
        random_state=seed,
        n_jobs=int(cfg.get("jobs", 4)),
    )
    rows = []
    for feature in data.columns:
        LOG.info("DML treatment: %s", feature)
        treatment = data[feature].to_numpy()
        std = float(np.std(treatment, ddof=1))
        row = {
            "feature": feature,
            "feature_std": std,
            "nonzero_fraction": float(np.mean(treatment != 0)),
            "n_samples": len(target),
            "n_controls": data.shape[1] - 1,
            "status": "estimated",
        }
        if not np.isfinite(std) or std == 0:
            row["status"] = "skipped_constant"
            rows.append(row)
            continue
        controls = data.drop(columns=feature).to_numpy()
        estimator = LinearDML(
            model_y=RandomForestRegressor(**rf_kwargs),
            model_t=RandomForestRegressor(**rf_kwargs),
            discrete_treatment=False,
            cv=folds,
            random_state=seed,
        )
        estimator.fit(Y=target, T=treatment, W=controls, inference=None)
        effect = _scalar(estimator.ate(X=None, T0=0, T1=1))
        row.update(
            unit_effect_dTg_per_feature_unit=effect,
            scaled_effect_dTg_per_1std=effect * std,
        )
        rows.append(row)
    results = pd.DataFrame(rows)
    if "scaled_effect_dTg_per_1std" not in results:
        results.to_csv(tables / "causal_effects.csv", index=False)
        raise ValueError("All DML treatments were constant; no effects can be estimated")
    results = results.sort_values(
        "scaled_effect_dTg_per_1std", key=lambda values: values.abs(), ascending=False
    ).reset_index(drop=True)
    results.to_csv(tables / "causal_effects.csv", index=False)
    metadata = {
        "n_rows_supplied": len(X),
        "n_rows_used": len(data),
        "excluded_nonfinite_target": int((~keep).sum()),
        "features": list(data.columns),
        "cross_fitting_folds": folds,
        "seed": seed,
        "nuisance_model": "RandomForestRegressor",
        "nuisance_parameters": rf_kwargs,
        "imputation_scope": "all supplied analysis rows before cross-fitting, as in notebook",
        "std_ddof": 1,
        "interpretation": "observational DML estimates conditional on measured controls",
    }
    (tables / "causal_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def run_shap(
    model, X_background: pd.DataFrame, X_explain: pd.DataFrame,
    out: Path, cfg: dict, *, background_centroids: pd.DataFrame,
) -> None:
    """Explain model.predict(array) using weighted k-means Kernel SHAP.

    Caller chooses background and explanation populations explicitly. Both
    frames must use the model's input columns in their training order and
    already contain finite numeric model inputs. The supplied k-means centres
    and their cluster weights are the background used in the article.
    """
    import shap

    tables, figures = _output_paths(out)
    if not X_background.columns.equals(X_explain.columns):
        raise ValueError("SHAP background and explanation columns must match in order")
    if not X_background.columns.is_unique:
        raise ValueError("SHAP descriptor column names must be unique")
    if len(X_background) == 0 or len(X_explain) == 0:
        raise ValueError("SHAP requires nonempty background and explanation populations")
    background_values = X_background.to_numpy(dtype=float)
    explain_values = X_explain.to_numpy(dtype=float)
    if not np.isfinite(background_values).all() or not np.isfinite(explain_values).all():
        raise ValueError("SHAP requires finite inputs; apply the fitted model's imputer first")
    seed = int(cfg.get("shap_seed", 43))
    k = min(int(cfg.get("shap_background", 100)), len(X_background))
    n = min(int(cfg.get("shap_samples", 500)), len(X_explain))
    nsamples = int(cfg.get("shap_nsamples", 500))
    batch_size = int(cfg.get("shap_prediction_batch", 2048))
    if min(k, n, nsamples, batch_size) < 1:
        raise ValueError("SHAP cluster, sample and prediction batch counts must be positive")
    if list(background_centroids.columns) != [*X_background.columns, 'cluster_weight'] or len(background_centroids) != k:
        raise ValueError('SHAP background does not match the descriptor order or cluster count')
    centers = background_centroids.loc[:, X_background.columns].to_numpy(dtype=float)
    weights = background_centroids['cluster_weight'].to_numpy(dtype=float, copy=True)
    if not np.isfinite(centers).all() or not np.isfinite(weights).all() or (weights <= 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError('Expected finite SHAP centres and positive normalized cluster weights')
    positions = pd.Series(np.arange(len(X_explain))).sample(n=n, random_state=seed).to_numpy()
    samples = X_explain.iloc[positions].copy()
    pd.DataFrame({"row_position": positions, "source_index": samples.index}).to_csv(
        tables / "shap_sample_indices.csv", index=False
    )
    pd.DataFrame({
        "row_position": np.arange(len(X_background)),
        "source_index": X_background.index,
    }).to_csv(tables / "shap_background_indices.csv", index=False)
    samples.to_csv(tables / "shap_sample_features.csv", index=False)

    def predict_batched(values):
        array = np.asarray(values, dtype=float)
        if array.ndim != 2 or array.shape[1] != X_background.shape[1]:
            raise ValueError(f"Unexpected SHAP model input shape: {array.shape}")
        if len(array) == 0:
            return np.empty(0, dtype=float)
        predictions = []
        for start in range(0, len(array), batch_size):
            batch = array[start:start + batch_size]
            prediction = np.asarray(model.predict(batch), dtype=float).reshape(-1)
            if len(prediction) != len(batch) or not np.isfinite(prediction).all():
                raise ValueError("Model returned invalid SHAP predictions")
            predictions.append(prediction)
        return np.concatenate(predictions)

    # Kernel SHAP uses NumPy's global RNG internally. Restore the caller's state
    # after both the approximation and beeswarm jitter have been generated.
    previous_state = np.random.get_state()
    np.random.seed(seed)
    try:
        from shap.utils._legacy import DenseData
        background = DenseData(centers, list(X_background.columns), None, weights)
        background_centroids.to_csv(tables / 'shap_background_centroids.csv', index=False)
        explainer = shap.KernelExplainer(model=predict_batched, data=background)
        LOG.info("Kernel SHAP: %d rows, %d background clusters, nsamples=%d", n, k, nsamples)
        values = np.asarray(
            explainer.shap_values(
                samples, nsamples=nsamples,
                l1_reg=cfg.get("shap_l1_reg", 0.0),
            ), dtype=float,
        )
        if values.ndim == 3 and values.shape[-1] == 1:
            values = values[..., 0]
        if values.shape != samples.shape or not np.isfinite(values).all():
            raise ValueError(f"Unexpected SHAP value shape or nonfinite values: {values.shape}")
        base = _scalar(explainer.expected_value)
        predicted = predict_batched(samples.to_numpy())
        reconstructed = base + values.sum(axis=1)
        residual = predicted - reconstructed
        additive = bool(np.allclose(predicted, reconstructed, rtol=1e-7, atol=1e-6))
        pd.DataFrame(values, columns=samples.columns).to_csv(
            tables / "shap_values.csv", index=False
        )
        pd.DataFrame({
            "row_position": positions,
            "source_index": samples.index,
            "prediction": predicted,
            "base_value": base,
            "base_plus_shap_sum": reconstructed,
            "additivity_residual": residual,
        }).to_csv(tables / "shap_additivity.csv", index=False)
        pd.DataFrame({
            "feature": samples.columns,
            "mean_absolute_shap": np.abs(values).mean(axis=0),
        }).sort_values("mean_absolute_shap", ascending=False).to_csv(
            tables / "shap_importance.csv", index=False
        )
        metadata = {
            "seed": seed,
            "n_background_population": len(X_background),
            "n_explanation_population": len(X_explain),
            "n_background_clusters": k,
            "n_explained": n,
            "nsamples": nsamples,
            "l1_reg": cfg.get("shap_l1_reg", 0.0),
            "prediction_batch_size": batch_size,
            "background": "archived weighted shap.kmeans centres from Dataset 1",
            "features": list(samples.columns),
            "expected_value": base,
            "additivity_passed": additive,
            "max_absolute_additivity_residual": float(np.abs(residual).max()),
            "additivity_atol": 1e-6,
            "additivity_rtol": 1e-7,
        }
        (tables / "shap_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        if not additive:
            raise RuntimeError("SHAP additivity check failed; see tables/shap_additivity.csv")
    finally:
        np.random.set_state(previous_state)
