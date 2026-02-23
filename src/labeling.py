"""
Trade labeling via vectorised forward simulation.

For every bar we ask: "if I went long (or short) here with ATR-based SL/TP,
would the trade WIN before the SL fires, all within the same Globex session?"

Labels:
    0 = Flat  (no high-confidence directional edge)
    1 = Buy   (long TP hit before long SL, within session)
    2 = Sell  (short TP hit before short SL, within session)

Also computes MFE / MAE regression targets for the TP and SL regressors.

Implementation uses numpy stride tricks + cumulative max/min — fully
vectorised, no Python loops. Memory scales as O(N × max_hold), which
is ~1.3 GB for 2.7 M bars × 120 hold at float32 — comfortable on 100 GB RAM.
"""
import logging

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_labels(
    df: pd.DataFrame,
    features: pd.DataFrame,
    cfg: dict,
    sl_atr_mult: float | None = None,
    tp_atr_mult: float | None = None,
) -> pd.DataFrame:
    """
    Returns a DataFrame with columns:
        label       int8  (0=flat, 1=buy, 2=sell)
        mfe         float32  max-favorable-excursion in points (long perspective)
        mae         float32  max-adverse-excursion in points   (long perspective)
        sl_pts      float32  SL distance used for this bar
        tp_pts      float32  TP distance used for this bar
    Index aligned with df.
    """
    lc = cfg["labeling"]
    sl_mult  = sl_atr_mult if sl_atr_mult is not None else lc["sl_atr_mult"]
    tp_mult  = tp_atr_mult if tp_atr_mult is not None else lc["tp_atr_mult"]
    max_hold = int(lc["max_hold_bars"])
    min_atr  = float(lc["min_atr"])

    atr_col = f"atr_{lc['atr_period']}"
    if atr_col not in features.columns:
        raise KeyError(f"Features missing '{atr_col}'. Run build_features first.")

    atr   = features[atr_col].values.astype(np.float32)
    sl_pts = (atr * sl_mult).astype(np.float32)
    tp_pts = (atr * tp_mult).astype(np.float32)

    entries     = df["close"].values.astype(np.float32)
    highs       = df["high"].values.astype(np.float32)
    lows        = df["low"].values.astype(np.float32)
    session_ids = df["session_id"].values.astype(np.int32)

    n = len(df)

    logger.info(
        "Labeling %d bars | max_hold=%d | sl×%.2f tp×%.2f",
        n, max_hold, sl_mult, tp_mult,
    )

    # ── Build future-window matrices ──────────────────────────────────────
    # future_highs[i, j] = high[i + 1 + j]   for j in 0 … max_hold-1
    pad_h = np.pad(highs,       (0, max_hold), constant_values=np.nan)
    pad_l = np.pad(lows,        (0, max_hold), constant_values=np.nan)
    pad_s = np.pad(session_ids, (0, max_hold), constant_values=-1)
    pad_e = np.pad(entries,     (0, max_hold), constant_values=np.nan)

    future_highs = sliding_window_view(pad_h, max_hold)[1:n + 1].astype(np.float32)
    future_lows  = sliding_window_view(pad_l, max_hold)[1:n + 1].astype(np.float32)
    future_sess  = sliding_window_view(pad_s, max_hold)[1:n + 1]

    # Boolean mask: same session AND not NaN
    same_session = (future_sess == session_ids[:, None])  # (n, max_hold)

    # For out-of-session slots substitute entry price so cummax/cummin stay neutral
    ent2d = entries[:, None]
    masked_h = np.where(same_session, future_highs, ent2d)
    masked_l = np.where(same_session, future_lows,  ent2d)

    # ── MFE / MAE (simple max/min over valid window) ──────────────────────
    mfe = np.maximum(0, masked_h.max(axis=1) - entries).astype(np.float32)
    mae = np.maximum(0, entries - masked_l.min(axis=1)).astype(np.float32)

    # ── Sequential TP/SL detection via cumulative max/min ────────────────
    # Long TP: first bar where running max high ≥ entry + tp
    # Long SL: first bar where running min low  ≤ entry - sl
    cum_max_h = np.maximum.accumulate(masked_h, axis=1)  # (n, max_hold)
    cum_min_l = np.minimum.accumulate(masked_l, axis=1)

    long_tp_hit = cum_max_h >= (ent2d + sl_pts[:, None] * (tp_mult / sl_mult))
    long_sl_hit = cum_min_l <= (ent2d - sl_pts[:, None])

    short_tp_hit = cum_min_l <= (ent2d - sl_pts[:, None] * (tp_mult / sl_mult))
    short_sl_hit = cum_max_h >= (ent2d + sl_pts[:, None])

    # Rebuild with correct tp_pts
    long_tp_hit  = cum_max_h >= (ent2d + tp_pts[:, None])
    long_sl_hit  = cum_min_l <= (ent2d - sl_pts[:, None])
    short_tp_hit = cum_min_l <= (ent2d - tp_pts[:, None])
    short_sl_hit = cum_max_h >= (ent2d + sl_pts[:, None])

    long_tp_j  = _first_true(long_tp_hit,  max_hold)
    long_sl_j  = _first_true(long_sl_hit,  max_hold)
    short_tp_j = _first_true(short_tp_hit, max_hold)
    short_sl_j = _first_true(short_sl_hit, max_hold)

    # ── Assign labels ─────────────────────────────────────────────────────
    # Buy:  long TP fires before long SL (and fires at all within window)
    # Sell: short TP fires before short SL
    # Conflict (both win): label Flat — too noisy to trade
    buy  = (long_tp_j  < long_sl_j)  & (long_tp_j  < max_hold)
    sell = (short_tp_j < short_sl_j) & (short_tp_j < max_hold)
    conflict = buy & sell

    labels = np.zeros(n, dtype=np.int8)
    labels[buy  & ~conflict] = 1
    labels[sell & ~conflict] = 2

    # Suppress signals on dead market bars
    labels[atr < min_atr] = 0

    # Bars that are outside valid entry window stay flat
    if "in_session" in df.columns:
        labels[~df["in_session"].values] = 0

    _log_label_dist(labels)

    return pd.DataFrame(
        {
            "label":  labels,
            "mfe":    mfe,
            "mae":    mae,
            "sl_pts": sl_pts,
            "tp_pts": tp_pts,
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _first_true(bool_arr: np.ndarray, sentinel: int) -> np.ndarray:
    """For each row return the column index of the first True, or sentinel if none."""
    n, m = bool_arr.shape
    col_idx = np.broadcast_to(np.arange(m, dtype=np.int32), (n, m))
    idx = np.where(bool_arr, col_idx, sentinel).min(axis=1)
    return idx


def _log_label_dist(labels: np.ndarray) -> None:
    n = len(labels)
    n_flat = (labels == 0).sum()
    n_buy  = (labels == 1).sum()
    n_sell = (labels == 2).sum()
    logger.info(
        "Labels → flat=%d (%.1f%%)  buy=%d (%.1f%%)  sell=%d (%.1f%%)",
        n_flat, 100 * n_flat / n,
        n_buy,  100 * n_buy  / n,
        n_sell, 100 * n_sell / n,
    )
