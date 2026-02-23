#!/usr/bin/env python3
"""
ES Futures ML Signal System — CLI entry point.

Commands
────────
  train               Full training pipeline (data → features → labels → Optuna → model)
  backtest            Run backtest on test-set data using saved model
  signal              Generate signal from latest (or specified) bar
  feature-importance  Print top features from the saved model

Examples
────────
  python main.py train
  python main.py backtest
  python main.py signal
  python main.py signal --date 2024-11-15
  python main.py feature-importance --top 30
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import yaml


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _setup_logging(level: str = "INFO") -> None:
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format=fmt)
    # Silence noisy third-party loggers
    for lib in ("xgboost", "optuna", "matplotlib"):
        logging.getLogger(lib).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def _load_cfg(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Sub-commands
# ---------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace, cfg: dict) -> None:
    from src.trainer import train
    model = train(cfg)
    print("\nTraining complete. Model saved to:", cfg["output"]["model_dir"])


def cmd_backtest(args: argparse.Namespace, cfg: dict) -> None:
    import json
    from src.backtester import run_backtest, sessions_to_dataframe
    from src.data_loader import load_all_data, split_data
    from src.features import build_features
    from src.live import _get_conf_threshold, _get_min_rr
    from src.model import ESSignalModel

    model_dir = cfg["output"]["model_dir"]
    if not (Path(model_dir) / "meta.pkl").exists():
        sys.exit(f"No model found in '{model_dir}'. Run 'python main.py train' first.")

    model = ESSignalModel.load(model_dir)
    conf_thr = _get_conf_threshold(cfg, model_dir)
    min_rr   = _get_min_rr(cfg, model_dir)

    df = load_all_data(cfg["data"]["path"], cfg["data"].get("cache_path"))
    _, _, test_df = split_data(df, cfg)

    from src.features import build_features
    all_feat  = build_features(df, cfg)
    test_feat = all_feat.loc[test_df.index]

    signals = model.predict(test_feat, confidence_threshold=conf_thr)
    stats   = run_backtest(test_df, signals, min_rr=min_rr, verbose=True)

    # Save per-session breakdown
    results_dir = Path(cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    sess_df = sessions_to_dataframe(stats)
    sess_df.to_csv(results_dir / "session_breakdown.csv", index=False)
    print(f"\nPer-session CSV saved to {results_dir / 'session_breakdown.csv'}")


def cmd_signal(args: argparse.Namespace, cfg: dict) -> None:
    from src.live import generate_signal
    generate_signal(cfg, as_of_date=args.date)


def cmd_feature_importance(args: argparse.Namespace, cfg: dict) -> None:
    from src.model import ESSignalModel
    model_dir = cfg["output"]["model_dir"]
    if not (Path(model_dir) / "meta.pkl").exists():
        sys.exit(f"No model found in '{model_dir}'.")
    model = ESSignalModel.load(model_dir)
    fi = model.feature_importance()
    print(fi.head(args.top).to_string(index=False))


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ES Futures ML Signal System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("train",     help="Train the model end-to-end")
    sub.add_parser("backtest",  help="Run backtest on test-set data")

    sig = sub.add_parser("signal", help="Generate a trading signal")
    sig.add_argument("--date", default=None,
                     help="As-of date (YYYY-MM-DD). Defaults to latest available bar.")

    fi = sub.add_parser("feature-importance", help="Print top feature importances")
    fi.add_argument("--top", type=int, default=20, help="How many features to show")

    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    _setup_logging(args.log_level)
    cfg = _load_cfg(args.config)

    dispatch = {
        "train":              cmd_train,
        "backtest":           cmd_backtest,
        "signal":             cmd_signal,
        "feature-importance": cmd_feature_importance,
    }

    dispatch[args.command](args, cfg)


if __name__ == "__main__":
    main()
