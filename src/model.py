"""
XGBoost model wrappers.

ESSignalModel bundles three XGBoost models:
  1. direction_clf  – XGBClassifier → 0 (flat), 1 (buy), 2 (sell)
  2. tp_reg         – XGBRegressor  → predicted TP distance in points
  3. sl_reg         – XGBRegressor  → predicted SL distance in points

The TP/SL regressors are trained on MFE / MAE targets computed during
labeling, so they learn to predict how far price has historically moved
from bars with similar feature profiles — giving truly dynamic stops.
"""
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

TICK = 0.25          # ES minimum tick size
MIN_SL = 2.0         # Floor: SL never smaller than 2 pts
MIN_TP = 4.0         # Floor: TP never smaller than 4 pts


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class ESSignalModel:
    """Container for direction classifier + TP/SL regressors."""

    def __init__(self, cfg: dict):
        mc = cfg["model"]
        n_jobs   = mc["n_jobs"]
        tree_method = mc.get("tree_method", "hist")
        dc = mc["direction"]
        rc = mc["regressor"]

        self.direction_clf = xgb.XGBClassifier(
            n_estimators     = dc["n_estimators"],
            max_depth        = dc["max_depth"],
            learning_rate    = dc["learning_rate"],
            subsample        = dc["subsample"],
            colsample_bytree = dc["colsample_bytree"],
            min_child_weight = dc["min_child_weight"],
            gamma            = dc["gamma"],
            reg_alpha        = dc.get("reg_alpha", 0.1),
            reg_lambda       = dc.get("reg_lambda", 1.0),
            n_jobs           = n_jobs,
            tree_method      = tree_method,
            objective        = "multi:softprob",
            num_class        = 3,
            eval_metric      = "mlogloss",
            early_stopping_rounds = dc["early_stopping_rounds"],
            random_state     = 42,
        )

        shared_reg = dict(
            n_estimators     = rc["n_estimators"],
            max_depth        = rc["max_depth"],
            learning_rate    = rc["learning_rate"],
            subsample        = rc["subsample"],
            colsample_bytree = rc["colsample_bytree"],
            min_child_weight = rc["min_child_weight"],
            n_jobs           = n_jobs,
            tree_method      = tree_method,
            objective        = "reg:squarederror",
            eval_metric      = "rmse",
            early_stopping_rounds = rc["early_stopping_rounds"],
            random_state     = 42,
        )
        self.tp_reg = xgb.XGBRegressor(**shared_reg)
        self.sl_reg = xgb.XGBRegressor(**shared_reg)

        self.cfg = cfg
        self.feature_names: list[str] = []
        self._fitted = False

    # ── Training ──────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: pd.DataFrame,
        labels_train: pd.DataFrame,
        X_val: pd.DataFrame,
        labels_val: pd.DataFrame,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        """
        Fit all three models.

        labels_train/val: DataFrame with columns [label, mfe, mae, sl_pts, tp_pts]
        """
        self.feature_names = list(X_train.columns)

        y_dir_tr = labels_train["label"].values.astype(np.int32)
        y_dir_va = labels_val["label"].values.astype(np.int32)

        # ── Direction classifier ─────────────────────────────────────────
        logger.info("Training direction classifier…")
        self.direction_clf.fit(
            X_train, y_dir_tr,
            eval_set=[(X_val, y_dir_va)],
            sample_weight=sample_weight,
            verbose=50,
        )

        # ── TP regressor (MFE target) ────────────────────────────────────
        # Train only on bars that had a directional signal in training data
        trade_mask_tr = y_dir_tr != 0
        trade_mask_va = y_dir_va != 0

        if trade_mask_tr.sum() > 100:
            logger.info(
                "Training TP regressor on %d trade bars…", trade_mask_tr.sum()
            )
            self.tp_reg.fit(
                X_train[trade_mask_tr],
                labels_train["mfe"].values[trade_mask_tr],
                eval_set=[(X_val[trade_mask_va], labels_val["mfe"].values[trade_mask_va])],
                verbose=30,
            )

            logger.info(
                "Training SL regressor on %d trade bars…", trade_mask_tr.sum()
            )
            self.sl_reg.fit(
                X_train[trade_mask_tr],
                labels_train["mae"].values[trade_mask_tr],
                eval_set=[(X_val[trade_mask_va], labels_val["mae"].values[trade_mask_va])],
                verbose=30,
            )
        else:
            logger.warning("Too few trade bars (%d) to train regressors.", trade_mask_tr.sum())

        self._fitted = True
        logger.info("All models fitted.")

    # ── Inference ─────────────────────────────────────────────────────────

    def predict(
        self,
        X: pd.DataFrame,
        confidence_threshold: float = 0.50,
    ) -> pd.DataFrame:
        """
        Returns DataFrame with columns:
            direction  int8  0=flat, 1=buy, 2=sell
            confidence float32  max class probability
            tp_pts     float32  predicted TP distance (pts)
            sl_pts     float32  predicted SL distance (pts)
            rr_ratio   float32  tp / sl
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call .fit() or .load() first.")

        probs = self.direction_clf.predict_proba(X)   # (n, 3)
        direction = np.argmax(probs, axis=1).astype(np.int8)
        confidence = probs.max(axis=1).astype(np.float32)

        # Suppress low-confidence signals → flat
        direction[confidence < confidence_threshold] = 0

        trade_mask = direction != 0
        tp_pred = np.zeros(len(X), dtype=np.float32)
        sl_pred = np.zeros(len(X), dtype=np.float32)

        if trade_mask.any() and self._fitted:
            X_trade = X[trade_mask]
            raw_tp  = self.tp_reg.predict(X_trade).astype(np.float32)
            raw_sl  = self.sl_reg.predict(X_trade).astype(np.float32)

            # Apply floors and round to nearest tick
            raw_tp = np.maximum(raw_tp, MIN_TP)
            raw_sl = np.maximum(raw_sl, MIN_SL)
            raw_tp = _round_tick(raw_tp)
            raw_sl = _round_tick(raw_sl)

            tp_pred[trade_mask] = raw_tp
            sl_pred[trade_mask] = raw_sl

        rr = np.where(sl_pred > 0, tp_pred / sl_pred, 0.0).astype(np.float32)

        return pd.DataFrame(
            {
                "direction":  direction,
                "confidence": confidence,
                "tp_pts":     tp_pred,
                "sl_pts":     sl_pred,
                "rr_ratio":   rr,
            },
            index=X.index,
        )

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, model_dir: str) -> None:
        path = Path(model_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.direction_clf.save_model(str(path / "direction_clf.ubj"))
        self.tp_reg.save_model(str(path / "tp_reg.ubj"))
        self.sl_reg.save_model(str(path / "sl_reg.ubj"))
        meta = {"feature_names": self.feature_names, "cfg": self.cfg}
        with open(path / "meta.pkl", "wb") as f:
            pickle.dump(meta, f)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, model_dir: str) -> "ESSignalModel":
        path = Path(model_dir)
        with open(path / "meta.pkl", "rb") as f:
            meta = pickle.load(f)
        obj = cls(meta["cfg"])
        obj.direction_clf.load_model(str(path / "direction_clf.ubj"))
        obj.tp_reg.load_model(str(path / "tp_reg.ubj"))
        obj.sl_reg.load_model(str(path / "sl_reg.ubj"))
        obj.feature_names = meta["feature_names"]
        obj._fitted = True
        logger.info("Model loaded from %s", path)
        return obj

    # ── Feature importance ────────────────────────────────────────────────

    def feature_importance(self) -> pd.DataFrame:
        scores = self.direction_clf.feature_importances_
        return (
            pd.DataFrame({"feature": self.feature_names, "importance": scores})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _round_tick(arr: np.ndarray) -> np.ndarray:
    """Round each value to the nearest ES tick (0.25 pts)."""
    return np.round(arr / TICK) * TICK


def build_sample_weights(labels: np.ndarray, tp_pts: np.ndarray, sl_pts: np.ndarray) -> np.ndarray:
    """
    Weight each training bar by its expected net-points contribution.

    Buy/Sell bars get weight proportional to their TP (rewarding high-value signals).
    Flat bars get weight = 1.0 (baseline).
    """
    w = np.ones(len(labels), dtype=np.float32)
    trade_mask = labels != 0
    # Normalise TP to [1, 5] range for weighting
    tp_norm = np.clip(tp_pts[trade_mask] / tp_pts[trade_mask].mean(), 0.5, 5.0)
    w[trade_mask] = tp_norm
    return w
