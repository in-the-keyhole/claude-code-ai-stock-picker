"""
Live signal generator.

Loads the latest bar(s) from the ES CSV data directory, computes features,
and outputs the current trading signal.

Usage (from main.py):
    python main.py signal          # signal from most-recent available bar
    python main.py signal --date 2024-11-15   # re-run for a historical date
"""
import json
import logging
from pathlib import Path

import pandas as pd

from .data_loader import load_all_data
from .features import build_features
from .model import ESSignalModel

logger = logging.getLogger(__name__)

LABEL_MAP = {0: "FLAT", 1: "BUY", 2: "SELL"}


def generate_signal(cfg: dict, as_of_date: str | None = None) -> dict:
    """
    Load data, build features, and return the signal for the latest (or
    requested) bar.

    Returns a dict with keys:
        datetime, direction, confidence, tp_pts, sl_pts, rr_ratio,
        entry_price, tp_price, sl_price, signal_str
    """
    model_dir = cfg["output"]["model_dir"]
    if not (Path(model_dir) / "meta.pkl").exists():
        raise FileNotFoundError(
            f"No trained model found in '{model_dir}'. Run 'python main.py train' first."
        )

    model = ESSignalModel.load(model_dir)

    conf_thr = _get_conf_threshold(cfg, model_dir)
    min_rr   = _get_min_rr(cfg, model_dir)

    # ── Load data ─────────────────────────────────────────────────────────
    df = load_all_data(cfg["data"]["path"], cfg["data"].get("cache_path"))

    if as_of_date:
        cutoff = pd.Timestamp(as_of_date).date()
        df = df[df["session_date"] <= cutoff]

    if df.empty:
        raise ValueError("No data available for the requested date range.")

    # Keep only the last session for feature calculation context
    # (retain enough history for indicator warmup — 200 bars minimum)
    WARMUP = 400
    df = df.tail(max(WARMUP, len(df)))

    # ── Build features ────────────────────────────────────────────────────
    feat = build_features(df, cfg)

    # ── Predict on last bar ───────────────────────────────────────────────
    last_feat = feat.tail(1)
    signals   = model.predict(last_feat, confidence_threshold=conf_thr)
    row       = signals.iloc[0]

    bar       = df.iloc[-1]
    direction = int(row["direction"])
    entry_px  = float(bar["close"])

    if direction == 1:    # Buy
        tp_price = round(entry_px + row["tp_pts"], 2)
        sl_price = round(entry_px - row["sl_pts"], 2)
    elif direction == 2:  # Sell
        tp_price = round(entry_px - row["tp_pts"], 2)
        sl_price = round(entry_px + row["sl_pts"], 2)
    else:
        tp_price = sl_price = None

    result = {
        "datetime":    df.index[-1].strftime("%Y-%m-%d %H:%M %Z"),
        "direction":   direction,
        "signal":      LABEL_MAP[direction],
        "confidence":  round(float(row["confidence"]), 4),
        "entry_price": round(entry_px, 2),
        "tp_pts":      round(float(row["tp_pts"]), 2) if direction != 0 else None,
        "sl_pts":      round(float(row["sl_pts"]), 2) if direction != 0 else None,
        "rr_ratio":    round(float(row["rr_ratio"]), 2) if direction != 0 else None,
        "tp_price":    tp_price,
        "sl_price":    sl_price,
        "passes_rr_filter": (row["rr_ratio"] >= min_rr) if direction != 0 else False,
    }

    _print_signal(result)
    return result


def _print_signal(r: dict) -> None:
    print("\n" + "═" * 50)
    print(f"  ES SIGNAL  —  {r['datetime']}")
    print("═" * 50)
    print(f"  Signal      : {r['signal']}")
    print(f"  Confidence  : {100 * r['confidence']:.1f}%")
    print(f"  Entry       : {r['entry_price']}")
    if r["direction"] != 0:
        print(f"  TP          : {r['tp_price']}  (+{r['tp_pts']} pts)")
        print(f"  SL          : {r['sl_price']}  (-{r['sl_pts']} pts)")
        print(f"  R:R         : {r['rr_ratio']:.2f}")
        print(f"  RR filter   : {'PASS' if r['passes_rr_filter'] else 'FAIL (skip)'}")
    print("═" * 50 + "\n")


def _get_conf_threshold(cfg: dict, model_dir: str) -> float:
    best_params_file = Path(cfg["output"]["results_dir"]) / "best_params.json"
    if best_params_file.exists():
        with open(best_params_file) as f:
            bp = json.load(f)
        return float(bp.get("confidence_threshold",
                            cfg["optimization"]["confidence_threshold_range"][0]))
    return float(cfg["optimization"]["confidence_threshold_range"][0])


def _get_min_rr(cfg: dict, model_dir: str) -> float:
    best_params_file = Path(cfg["output"]["results_dir"]) / "best_params.json"
    if best_params_file.exists():
        with open(best_params_file) as f:
            bp = json.load(f)
        return float(bp.get("min_rr", 1.5))
    return 1.5
