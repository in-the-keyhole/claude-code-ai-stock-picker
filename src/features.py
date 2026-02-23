"""
Feature engineering for ES futures ML model.

All indicators are computed strictly from past data (no look-ahead).
Session-level statistics use expanding windows within each session.
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EPS = 1e-10


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compute all features and return a DataFrame aligned with df's index."""
    fc = cfg["features"]
    logger.info("Building features for %d bars…", len(df))

    feat = pd.DataFrame(index=df.index)

    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]
    v = df["volume"]

    # ── Price-action ─────────────────────────────────────────────────────
    for n in fc["lookback_returns"]:
        feat[f"ret_{n}"] = c.pct_change(n)

    # Candle shape (normalised by range)
    candle_range = (h - l).clip(lower=EPS)
    feat["candle_body"]    = (c - o) / candle_range
    feat["candle_pos"]     = (c - l) / candle_range
    feat["upper_wick"]     = (h - np.maximum(o, c)) / candle_range
    feat["lower_wick"]     = (np.minimum(o, c) - l) / candle_range

    # ── EMAs & trend ─────────────────────────────────────────────────────
    emas = {}
    for p in fc["ema_periods"]:
        e = _ema(c, p)
        emas[p] = e
        feat[f"ema_{p}_dist"]  = (c - e) / (c + EPS)       # distance as fraction
        feat[f"ema_{p}_slope"] = e.pct_change(5)            # 5-bar slope

    # EMA crossovers (fast > slow)
    pairs = [(5, 20), (10, 50), (20, 100), (50, 200)]
    for fast, slow in pairs:
        if fast in emas and slow in emas:
            feat[f"cross_{fast}_{slow}"] = (emas[fast] > emas[slow]).astype(np.float32)

    # ── Volatility ───────────────────────────────────────────────────────
    atrs = {}
    for p in fc["atr_periods"]:
        a = _atr(h, l, c, p)
        atrs[p] = a
        feat[f"atr_{p}"] = a

    atr14 = atrs[14]
    feat["atr_ratio"]  = atr14 / (atr14.rolling(50, min_periods=1).mean() + EPS)
    feat["hv_20"]      = c.pct_change().rolling(20).std() * np.sqrt(252 * 390)

    bb_up, bb_mid, bb_lo, bbw, pct_b = _bollinger(c, fc["bb_period"], fc["bb_std"])
    feat["bb_width"]  = bbw
    feat["bb_pct_b"]  = pct_b
    feat["bb_dist_up"] = (bb_up - c) / (atr14 + EPS)
    feat["bb_dist_lo"] = (c - bb_lo) / (atr14 + EPS)

    # ── Momentum / oscillators ───────────────────────────────────────────
    for p in fc["rsi_periods"]:
        feat[f"rsi_{p}"] = _rsi(c, p)

    macd_line, macd_sig, macd_hist = _macd(c, fc["macd_fast"], fc["macd_slow"], fc["macd_signal"])
    feat["macd_line"] = macd_line / (atr14 + EPS)
    feat["macd_hist"] = macd_hist / (atr14 + EPS)
    feat["macd_cross"] = (macd_line > macd_sig).astype(np.float32)

    stoch_k, stoch_d = _stochastic(h, l, c, fc["stoch_period"], fc["stoch_smooth"])
    feat["stoch_k"]   = stoch_k
    feat["stoch_d"]   = stoch_d
    feat["stoch_diff"] = stoch_k - stoch_d

    feat["cci_20"]       = _cci(h, l, c, fc["cci_period"])
    feat["williams_r"]   = _williams_r(h, l, c, fc["williams_period"])

    # ── Volume ───────────────────────────────────────────────────────────
    vol_ma = v.rolling(fc["volume_ma_period"], min_periods=1).mean()
    feat["vol_ratio"]   = v / (vol_ma + EPS)

    bv = df["bid_vol"].clip(lower=0)
    av = df["ask_vol"].clip(lower=0)
    total_bav = bv + av + EPS
    feat["order_flow_imb"] = (av - bv) / total_bav   # +1 = all ask, -1 = all bid
    feat["bid_ask_ratio"]  = bv / (av + EPS)

    feat["obv_norm"] = _obv_normalised(c, v)

    # ── Session-based (expanding within session — no look-ahead) ─────────
    feat = _add_session_features(feat, df, atr14)

    # ── Time encoding ────────────────────────────────────────────────────
    hour    = df.index.hour + df.index.minute / 60.0
    dow     = df.index.dayofweek
    feat["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    feat["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    feat["dow_sin"]  = np.sin(2 * np.pi * dow / 5)
    feat["dow_cos"]  = np.cos(2 * np.pi * dow / 5)

    feat.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Fill NaNs (mostly at the start of the series before indicators warm up)
    feat.ffill(inplace=True)
    feat.fillna(0, inplace=True)

    logger.info("Feature matrix: %d rows × %d cols", *feat.shape)
    return feat.astype(np.float32)


# ---------------------------------------------------------------------------
# Session features (no look-ahead)
# ---------------------------------------------------------------------------

def _add_session_features(feat: pd.DataFrame, df: pd.DataFrame, atr14: pd.Series) -> pd.DataFrame:
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    bv, av = df["bid_vol"].clip(lower=0), df["ask_vol"].clip(lower=0)

    # Session open price (first bar of each session)
    sess_open = df.groupby("session_id")["open"].transform("first")

    # Expanding session high/low/VWAP (strictly past data)
    sess_high  = df.groupby("session_id")["high"].transform(lambda x: x.expanding().max())
    sess_low   = df.groupby("session_id")["low"].transform(lambda x: x.expanding().min())

    tp_vol = c * v
    cum_tp  = df.groupby("session_id")[["close"]].transform(lambda x: x.expanding().sum())  # placeholder
    # Proper VWAP: cumsum(close*vol) / cumsum(vol)
    vwap = (df.groupby("session_id").apply(
        lambda g: (g["close"] * g["volume"]).cumsum() / g["volume"].cumsum().clip(lower=EPS)
    ).reset_index(level=0, drop=True))

    # CVD: cumulative (ask_vol - bid_vol) within session
    cvd = df.groupby("session_id").apply(
        lambda g: (g["ask_vol"] - g["bid_vol"]).cumsum()
    ).reset_index(level=0, drop=True)

    # Session progress: minutes elapsed / 1320 (22h session)
    sess_start_dt = df.groupby("session_id").apply(
        lambda g: g.index.min()
    ).reindex(df["session_id"].values).values  # one per bar (broadcasting trick below)
    # Simpler: use bar position within session
    sess_bar_idx = df.groupby("session_id").cumcount()
    feat["session_progress"] = (sess_bar_idx / 1320.0).clip(0, 1).astype(np.float32)

    norm = atr14 + EPS
    feat["dist_sess_open"]  = (c - sess_open)  / norm
    feat["dist_sess_high"]  = (c - sess_high)  / norm
    feat["dist_sess_low"]   = (c - sess_low)   / norm
    feat["sess_range_norm"] = (sess_high - sess_low) / norm
    feat["vwap_dist"]       = (c - vwap)        / norm
    feat["cvd_norm"]        = cvd / (v.rolling(200, min_periods=1).mean() * 100 + EPS)

    return feat


# ---------------------------------------------------------------------------
# Indicator implementations (all vectorised with pandas, no look-ahead)
# ---------------------------------------------------------------------------

def _ema(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(span=period, adjust=False).mean()


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / (loss + EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def _macd(close: pd.Series, fast: int, slow: int, signal: int):
    ema_fast   = _ema(close, fast)
    ema_slow   = _ema(close, slow)
    macd_line  = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    return macd_line, signal_line, macd_line - signal_line


def _bollinger(close: pd.Series, period: int, std_mult: float):
    mid   = close.rolling(period, min_periods=1).mean()
    sigma = close.rolling(period, min_periods=1).std().fillna(0)
    up    = mid + std_mult * sigma
    lo    = mid - std_mult * sigma
    width = (up - lo) / (mid + EPS)
    pct_b = (close - lo) / (up - lo + EPS)
    return up, mid, lo, width, pct_b


def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series, period: int, smooth: int):
    lo_n  = low.rolling(period, min_periods=1).min()
    hi_n  = high.rolling(period, min_periods=1).max()
    k = 100.0 * (close - lo_n) / (hi_n - lo_n + EPS)
    d = k.rolling(smooth, min_periods=1).mean()
    return k, d


def _cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    tp   = (high + low + close) / 3.0
    tp_ma = tp.rolling(period, min_periods=1).mean()
    mad  = tp.rolling(period, min_periods=1).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - tp_ma) / (0.015 * mad + EPS)


def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    hi_n = high.rolling(period, min_periods=1).max()
    lo_n = low.rolling(period, min_periods=1).min()
    return -100.0 * (hi_n - close) / (hi_n - lo_n + EPS)


def _obv_normalised(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * volume).cumsum()
    # Normalise by 200-bar rolling mean of volume
    scale = volume.rolling(200, min_periods=1).mean() * 200 + EPS
    return obv / scale
