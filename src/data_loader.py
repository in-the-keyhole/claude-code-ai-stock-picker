"""
Data loading and preprocessing for ES 1-minute futures data.

Each CSV file covers one calendar day (00:00–23:59 ET).
A Globex "session" spans 6 PM ET on day D-1 through 4 PM ET on day D.
The 4 PM–6 PM maintenance window is excluded.
"""
import glob
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytz
from tqdm import tqdm

logger = logging.getLogger(__name__)
ET = pytz.timezone("America/New_York")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_all_data(data_path: str, cache_path: str | None = None) -> pd.DataFrame:
    """Load all ES CSVs and return a unified, pre-processed DataFrame.

    Columns returned (in addition to the index):
        open, high, low, close, volume, n_trades, bid_vol, ask_vol,
        session_id  – integer identifying each Globex trading session
        session_date – the NY calendar date the session belongs to (date object)
        in_session   – True when the bar falls inside valid trading hours
    """
    cache_file = Path(cache_path) / "es_data.parquet" if cache_path else None

    if cache_file and cache_file.exists():
        logger.info("Loading cached data from %s", cache_file)
        return pd.read_parquet(cache_file)

    logger.info("Scanning %s for CSV files…", data_path)
    csv_files = sorted(glob.glob(os.path.join(data_path, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_path}")
    logger.info("Found %d files", len(csv_files))

    chunks = []
    for path in tqdm(csv_files, desc="Loading CSVs"):
        try:
            chunks.append(_read_csv(path))
        except Exception as exc:
            logger.warning("Skipping %s: %s", path, exc)

    df = pd.concat(chunks, ignore_index=False)
    df = df[~df.index.duplicated(keep="first")]
    df.sort_index(inplace=True)
    df = _add_session_columns(df)

    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_file)
        logger.info("Cached to %s", cache_file)

    _log_summary(df)
    return df


def split_data(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (full_train, val_subset, test) DataFrames using session_date boundaries."""
    train_end   = pd.Timestamp(cfg["training"]["train_end"]).date()
    val_start   = pd.Timestamp(cfg["training"]["val_start"]).date()
    test_start  = pd.Timestamp(cfg["training"]["test_start"]).date()

    train = df[df["session_date"] <= train_end].copy()
    val   = df[(df["session_date"] >= val_start) & (df["session_date"] <= train_end)].copy()
    test  = df[df["session_date"] >= test_start].copy()

    logger.info(
        "Split → train=%d bars (%d sessions), val=%d bars (%d sessions), test=%d bars (%d sessions)",
        len(train), train["session_id"].nunique(),
        len(val),   val["session_id"].nunique(),
        len(test),  test["session_id"].nunique(),
    )
    return train, val, test


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    df = df.rename(columns={
        "Date": "date_str", "Time": "time_str",
        "Open": "open", "High": "high", "Low": "low", "Last": "close",
        "Volume": "volume", "NumberOfTrades": "n_trades",
        "BidVolume": "bid_vol", "AskVolume": "ask_vol",
    })

    dt_str = df["date_str"].str.strip() + " " + df["time_str"].str.strip()
    dt_naive = pd.to_datetime(dt_str, format="%Y/%m/%d %H:%M:%S", errors="coerce")

    # Localize to Eastern Time; handle DST ambiguity by inferring
    dt_et = dt_naive.dt.tz_localize(ET, ambiguous="infer", nonexistent="shift_forward")

    df.index = dt_et
    df.index.name = "datetime"

    keep = ["open", "high", "low", "close", "volume", "n_trades", "bid_vol", "ask_vol"]
    df = df[keep].apply(pd.to_numeric, errors="coerce")
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)

    return df


def _add_session_columns(df: pd.DataFrame) -> pd.DataFrame:
    hours = df.index.hour

    # Remove maintenance window: 4 PM – 6 PM ET
    df = df[(hours < 16) | (hours >= 18)].copy()
    hours = df.index.hour  # refresh after filter

    # Assign session_date:
    #   00:00–15:59 → current calendar date
    #   18:00–23:59 → next calendar date  (overnight portion belongs to tomorrow's session)
    base_dates = pd.to_datetime(pd.Series(df.index.date, index=df.index))
    session_date = base_dates.copy()
    eve_mask = hours >= 18
    session_date[eve_mask] = base_dates[eve_mask] + pd.Timedelta(days=1)

    df["session_date"] = session_date.dt.date

    # Integer session ID (useful for numpy comparisons)
    codes, _ = pd.factorize(df["session_date"].astype(str))
    df["session_id"] = codes

    # Mark bars that are inside the valid entry window
    # Entry allowed: 18:00 ET onward, and before 15:45 ET (via config default)
    in_sess = (hours >= 18) | (hours < 16)   # already filtered maint window
    # Exclude last ~15 min before close to avoid forced closes on entries
    close_cutoff = (hours > 15) | ((hours == 15) & (df.index.minute > 44))
    df["in_session"] = in_sess & ~close_cutoff

    return df


def _log_summary(df: pd.DataFrame) -> None:
    logger.info(
        "Loaded %s bars | %s – %s | %d sessions",
        f"{len(df):,}",
        df.index.min().strftime("%Y-%m-%d"),
        df.index.max().strftime("%Y-%m-%d"),
        df["session_id"].nunique(),
    )
