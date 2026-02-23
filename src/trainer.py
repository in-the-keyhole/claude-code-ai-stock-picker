"""
Full training pipeline.

Steps
─────
1.  Load & cache all ES 1-minute data.
2.  Compute features (no look-ahead).
3.  Compute labels + MFE/MAE via forward simulation.
4.  Hyperparameter optimisation with Optuna.
    - Objective: net points on validation set (direct trading metric).
    - Optimises: XGBoost hyperparams, SL/TP ATR multipliers,
                 confidence threshold, flat class undersample ratio.
5.  Retrain on full train set with best params.
6.  Evaluate on held-out test set.
7.  Save model + results.
"""
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.utils import resample

from .backtester import run_backtest
from .data_loader import load_all_data, split_data
from .features import build_features
from .labeling import compute_labels
from .model import ESSignalModel, build_sample_weights

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def train(cfg: dict) -> ESSignalModel:
    """Run the complete training pipeline. Returns a fitted ESSignalModel."""

    # ── 1. Load data ──────────────────────────────────────────────────────
    df = load_all_data(cfg["data"]["path"], cfg["data"].get("cache_path"))
    train_df, val_df, test_df = split_data(df, cfg)

    # ── 2. Features ───────────────────────────────────────────────────────
    logger.info("Computing features…")
    # Build on the full dataset so indicators have proper history across splits
    all_feat = build_features(df, cfg)
    train_feat = all_feat.loc[train_df.index]
    val_feat   = all_feat.loc[val_df.index]
    test_feat  = all_feat.loc[test_df.index]

    # ── 3. Labels (initial ATR multipliers) ──────────────────────────────
    logger.info("Computing labels for training set…")
    train_labels = compute_labels(train_df, train_feat, cfg)
    val_labels   = compute_labels(val_df,   val_feat,   cfg)
    test_labels  = compute_labels(test_df,  test_feat,  cfg)

    # ── 4. Optuna optimisation ────────────────────────────────────────────
    logger.info("Starting Optuna hyperparameter search…")
    best_params = _optimise(
        train_df, train_feat, train_labels,
        val_df,   val_feat,   val_labels,
        cfg,
    )
    logger.info("Best params: %s", json.dumps(
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best_params.items()}
    ))

    # ── 5. Recompute labels with best ATR multipliers ─────────────────────
    best_sl = best_params["sl_atr_mult"]
    best_tp = best_params["tp_atr_mult"]
    logger.info("Recomputing labels with best SL×%.2f TP×%.2f…", best_sl, best_tp)
    train_labels = compute_labels(train_df, train_feat, cfg, best_sl, best_tp)
    val_labels   = compute_labels(val_df,   val_feat,   cfg, best_sl, best_tp)

    # ── 6. Retrain with best hyperparams ─────────────────────────────────
    best_cfg = _apply_best_params(cfg, best_params)
    flat_ratio = int(best_params.get("flat_undersample_ratio",
                                     cfg["training"]["flat_undersample_ratio"]))

    X_tr, y_tr = _prepare_xy(train_feat, train_labels, flat_ratio)
    X_va, y_va = _prepare_xy(val_feat,   val_labels,   flat_ratio)

    logger.info("Training final model — train=%d bars, val=%d bars", len(X_tr), len(X_va))
    weights = build_sample_weights(
        y_tr["label"].values,
        y_tr["tp_pts"].values,
        y_tr["sl_pts"].values,
    )
    model = ESSignalModel(best_cfg)
    model.fit(X_tr, y_tr, X_va, y_va, sample_weight=weights)

    # ── 7. Evaluate on test set ───────────────────────────────────────────
    conf_thr = best_params.get("confidence_threshold",
                               cfg["optimization"]["confidence_threshold_range"][0])
    min_rr   = best_params.get("min_rr", 1.5)

    logger.info("Evaluating on test set…")
    test_signals = model.predict(test_feat, confidence_threshold=conf_thr)
    test_stats   = run_backtest(test_df, test_signals, min_rr=min_rr, verbose=True)

    # ── 8. Save ───────────────────────────────────────────────────────────
    model_dir = cfg["output"]["model_dir"]
    model.save(model_dir)

    results_dir = Path(cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "test_stats.json", "w") as f:
        json.dump(
            {k: v for k, v in test_stats.items() if k != "sessions"},
            f, indent=2,
        )
    with open(results_dir / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)

    # Save feature importances
    fi = model.feature_importance()
    fi.to_csv(results_dir / "feature_importance.csv", index=False)

    logger.info("Training complete. Results in %s", results_dir)
    return model


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

def _optimise(
    train_df, train_feat, train_labels,
    val_df, val_feat, val_labels,
    cfg: dict,
) -> dict:
    oc = cfg["optimization"]
    sl_range   = oc["sl_atr_mult_range"]
    tp_range   = oc["tp_atr_mult_range"]
    ct_range   = oc["confidence_threshold_range"]
    fr_range   = oc["flat_undersample_ratio_range"]

    def objective(trial: optuna.Trial) -> float:
        sl_mult  = trial.suggest_float("sl_atr_mult",           sl_range[0],  sl_range[1])
        tp_mult  = trial.suggest_float("tp_atr_mult",           tp_range[0],  tp_range[1])
        conf_thr = trial.suggest_float("confidence_threshold",  ct_range[0],  ct_range[1])
        flat_r   = trial.suggest_int("flat_undersample_ratio",  fr_range[0],  fr_range[1])
        min_rr   = trial.suggest_float("min_rr", 1.0, 3.0)

        # XGBoost hyperparams
        max_depth    = trial.suggest_int("max_depth",       3, 9)
        lr           = trial.suggest_float("learning_rate", 0.005, 0.1, log=True)
        n_est        = trial.suggest_int("n_estimators",    300, 1500)
        subsample    = trial.suggest_float("subsample",     0.6, 1.0)
        colsample    = trial.suggest_float("colsample_bytree", 0.6, 1.0)
        mcw          = trial.suggest_int("min_child_weight", 1, 30)
        gamma        = trial.suggest_float("gamma",         0.0, 0.5)
        reg_alpha    = trial.suggest_float("reg_alpha",     0.0, 1.0)
        reg_lambda   = trial.suggest_float("reg_lambda",    0.5, 5.0)

        # Recompute labels for this trial's SL/TP
        try:
            tr_lbl = compute_labels(train_df, train_feat, cfg, sl_mult, tp_mult)
            va_lbl = compute_labels(val_df,   val_feat,   cfg, sl_mult, tp_mult)
        except Exception:
            return -1e9

        X_tr, y_tr = _prepare_xy(train_feat, tr_lbl, flat_r)
        X_va, y_va = _prepare_xy(val_feat,   va_lbl, flat_r)

        if len(X_tr) < 1000 or len(X_va) < 200:
            return -1e9

        # Build a quick model (fewer estimators for speed)
        trial_cfg = _apply_best_params(cfg, {
            "max_depth": max_depth, "learning_rate": lr, "n_estimators": n_est,
            "subsample": subsample, "colsample_bytree": colsample,
            "min_child_weight": mcw, "gamma": gamma,
            "reg_alpha": reg_alpha, "reg_lambda": reg_lambda,
        })

        try:
            model = ESSignalModel(trial_cfg)
            weights = build_sample_weights(
                y_tr["label"].values, y_tr["tp_pts"].values, y_tr["sl_pts"].values
            )
            model.fit(X_tr, y_tr, X_va, y_va, sample_weight=weights)
        except Exception as exc:
            logger.debug("Trial failed: %s", exc)
            return -1e9

        signals = model.predict(val_feat, confidence_threshold=conf_thr)
        stats   = run_backtest(val_df, signals, min_rr=min_rr)
        return stats["avg_net_pts_session"]   # Optimisation target

    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=20)
    study   = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        objective,
        n_trials=oc["n_trials"],
        timeout=oc.get("timeout"),
        n_jobs=1,                 # Sequential — avoids memory spikes on 100 GB machine
        show_progress_bar=True,
    )

    logger.info(
        "Optuna: best val avg_pts/session = %.3f", study.best_value
    )
    return study.best_params


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _prepare_xy(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    flat_ratio: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Under-sample the flat class and return aligned (X, y) DataFrames.
    """
    lbl = labels["label"].values
    signal_idx = np.where(lbl != 0)[0]
    flat_idx   = np.where(lbl == 0)[0]

    # Keep at most flat_ratio × n_signals flat bars (random sample)
    max_flat = flat_ratio * max(len(signal_idx), 1)
    if len(flat_idx) > max_flat:
        rng = np.random.default_rng(42)
        flat_idx = rng.choice(flat_idx, size=max_flat, replace=False)
        flat_idx = np.sort(flat_idx)

    keep_idx = np.sort(np.concatenate([signal_idx, flat_idx]))
    X = features.iloc[keep_idx]
    y = labels.iloc[keep_idx]
    return X, y


def _apply_best_params(cfg: dict, params: dict) -> dict:
    """Return a deep copy of cfg with Optuna hyperparams injected."""
    import copy
    c = copy.deepcopy(cfg)
    dc = c["model"]["direction"]
    for key in ["max_depth", "learning_rate", "n_estimators", "subsample",
                "colsample_bytree", "min_child_weight", "gamma", "reg_alpha", "reg_lambda"]:
        if key in params:
            dc[key] = params[key]
    return c
