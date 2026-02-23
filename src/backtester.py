"""
Backtester for ES futures signal model.

Simulates trades bar-by-bar using model signals and dynamic SL/TP levels.
Enforces all session rules:
  - One position at a time (no pyramiding).
  - Positions force-closed at 3:55 PM ET if still open.
  - No new entries after 3:45 PM ET.
  - No trades opened during 4 PM – 6 PM maintenance window.

Optimization metric: net points per session (cumulative TP hits minus SL hits).
"""
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FORCE_CLOSE_HOUR   = 15
FORCE_CLOSE_MINUTE = 55
LAST_ENTRY_HOUR    = 15
LAST_ENTRY_MINUTE  = 45


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    entry_time:  pd.Timestamp
    entry_price: float
    direction:   int          # 1 = long, -1 = short
    tp_price:    float
    sl_price:    float
    exit_time:   Optional[pd.Timestamp] = None
    exit_price:  Optional[float] = None
    exit_reason: str = ""     # "tp", "sl", "force_close"
    pnl_pts:     float = 0.0


@dataclass
class SessionStats:
    session_date: object
    trades: list = field(default_factory=list)

    @property
    def net_points(self) -> float:
        return sum(t.pnl_pts for t in self.trades)

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def n_wins(self) -> int:
        return sum(1 for t in self.trades if t.pnl_pts > 0)

    @property
    def win_rate(self) -> float:
        return self.n_wins / self.n_trades if self.n_trades else 0.0


# ---------------------------------------------------------------------------
# Main backtest function
# ---------------------------------------------------------------------------

def run_backtest(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    min_rr: float = 1.0,
    verbose: bool = False,
) -> dict:
    """
    Simulate trading from model signals.

    Parameters
    ----------
    df : OHLCV + session columns
    signals : output of ESSignalModel.predict()  (direction, tp_pts, sl_pts, …)
    min_rr  : minimum reward/risk ratio to take a trade (filter weak signals)

    Returns
    -------
    dict with aggregate statistics and per-session breakdown.
    """
    assert len(df) == len(signals), "df and signals must be aligned"

    sessions = df["session_id"].values
    dates    = df["session_date"].values
    hours    = df.index.hour
    minutes  = df.index.minute
    closes   = df["close"].values
    highs    = df["high"].values
    lows     = df["low"].values

    dirs     = signals["direction"].values.astype(np.int8)
    tp_pts   = signals["tp_pts"].values.astype(np.float32)
    sl_pts   = signals["sl_pts"].values.astype(np.float32)
    rr       = signals["rr_ratio"].values.astype(np.float32)

    all_sessions: dict[object, SessionStats] = {}
    current_session_id = None
    current_sess_stats: Optional[SessionStats] = None
    open_trade: Optional[Trade] = None

    n = len(df)

    for i in range(n):
        sess_id   = sessions[i]
        sess_date = dates[i]
        hour      = hours[i]
        minute    = minutes[i]
        price     = closes[i]
        high      = highs[i]
        low       = lows[i]
        bar_time  = df.index[i]

        # ── Session boundary ──────────────────────────────────────────
        if sess_id != current_session_id:
            # Force close any position at previous session end
            if open_trade is not None:
                _force_close(open_trade, price, bar_time, "session_end")
                current_sess_stats.trades.append(open_trade)
                open_trade = None

            current_session_id = sess_id
            current_sess_stats = SessionStats(session_date=sess_date)
            all_sessions[sess_id] = current_sess_stats

        # ── Maintenance window: skip ──────────────────────────────────
        if 16 <= hour < 18:
            continue

        # ── Force close at session end ────────────────────────────────
        is_force_close_bar = (
            (hour == FORCE_CLOSE_HOUR and minute >= FORCE_CLOSE_MINUTE)
            or hour == 16
        )
        if is_force_close_bar and open_trade is not None:
            _force_close(open_trade, price, bar_time, "force_close")
            current_sess_stats.trades.append(open_trade)
            open_trade = None
            continue  # don't enter new trades on force-close bar

        # ── Manage open trade: check SL/TP ───────────────────────────
        if open_trade is not None:
            if open_trade.direction == 1:   # Long
                if low <= open_trade.sl_price:
                    _close_trade(open_trade, open_trade.sl_price, bar_time, "sl")
                    current_sess_stats.trades.append(open_trade)
                    open_trade = None
                elif high >= open_trade.tp_price:
                    _close_trade(open_trade, open_trade.tp_price, bar_time, "tp")
                    current_sess_stats.trades.append(open_trade)
                    open_trade = None
            else:  # Short
                if high >= open_trade.sl_price:
                    _close_trade(open_trade, open_trade.sl_price, bar_time, "sl")
                    current_sess_stats.trades.append(open_trade)
                    open_trade = None
                elif low <= open_trade.tp_price:
                    _close_trade(open_trade, open_trade.tp_price, bar_time, "tp")
                    current_sess_stats.trades.append(open_trade)
                    open_trade = None

        # ── Entry logic ───────────────────────────────────────────────
        if open_trade is not None:
            continue  # already in a trade

        # No entries after last_entry cutoff
        past_entry_cutoff = (
            (hour == LAST_ENTRY_HOUR and minute > LAST_ENTRY_MINUTE)
            or hour > LAST_ENTRY_HOUR
        )
        if past_entry_cutoff:
            continue

        direction = int(dirs[i])
        if direction == 0:
            continue

        # Filter by minimum R:R
        if rr[i] < min_rr:
            continue

        tp_dist = float(tp_pts[i])
        sl_dist = float(sl_pts[i])
        if tp_dist <= 0 or sl_dist <= 0:
            continue

        entry_price = price
        if direction == 1:   # Long
            tp_price = entry_price + tp_dist
            sl_price = entry_price - sl_dist
        else:                # Short  (direction == 2 → -1 internally)
            tp_price = entry_price - tp_dist
            sl_price = entry_price + sl_dist

        open_trade = Trade(
            entry_time  = bar_time,
            entry_price = entry_price,
            direction   = 1 if direction == 1 else -1,
            tp_price    = tp_price,
            sl_price    = sl_price,
        )

    # ── Close any trade still open at the very end ────────────────────────
    if open_trade is not None and current_sess_stats is not None:
        _force_close(open_trade, closes[-1], df.index[-1], "end_of_data")
        current_sess_stats.trades.append(open_trade)

    return _compute_stats(all_sessions, verbose=verbose)


# ---------------------------------------------------------------------------
# Stats aggregation
# ---------------------------------------------------------------------------

def _compute_stats(sessions: dict, verbose: bool = False) -> dict:
    all_trades = [t for s in sessions.values() for t in s.trades]
    if not all_trades:
        return _empty_stats()

    pnls = np.array([t.pnl_pts for t in all_trades])
    sess_pts = np.array([s.net_points for s in sessions.values()])

    wins   = pnls[pnls > 0]
    losses = pnls[pnls < 0]

    net_points_total = pnls.sum()
    avg_sess_pts     = sess_pts.mean()

    # Drawdown (cumulative)
    cum = np.cumsum(pnls)
    running_max = np.maximum.accumulate(cum)
    drawdown = running_max - cum
    max_dd = drawdown.max()

    # Sharpe approximation (daily net points)
    sharpe = (sess_pts.mean() / (sess_pts.std() + 1e-10)) * np.sqrt(252)

    stats = {
        "net_points_total":   round(float(net_points_total), 2),
        "avg_net_pts_session": round(float(avg_sess_pts), 2),
        "n_trades":           len(all_trades),
        "n_sessions":         len(sessions),
        "win_rate":           round(float(len(wins) / len(pnls)), 4),
        "avg_win_pts":        round(float(wins.mean() if len(wins) else 0), 2),
        "avg_loss_pts":       round(float(losses.mean() if len(losses) else 0), 2),
        "profit_factor":      round(float(wins.sum() / (-losses.sum() + 1e-10)), 3),
        "max_drawdown_pts":   round(float(max_dd), 2),
        "sharpe_approx":      round(float(sharpe), 3),
        "sessions":           sessions,
    }

    if verbose:
        _print_stats(stats)

    return stats


def _print_stats(s: dict) -> None:
    logger.info("=" * 55)
    logger.info("  BACKTEST RESULTS")
    logger.info("=" * 55)
    logger.info("  Net Points Total   : %+.1f", s["net_points_total"])
    logger.info("  Avg pts / session  : %+.2f", s["avg_net_pts_session"])
    logger.info("  Trades             : %d  (over %d sessions)", s["n_trades"], s["n_sessions"])
    logger.info("  Win Rate           : %.1f%%", 100 * s["win_rate"])
    logger.info("  Avg Win / Avg Loss : %+.2f / %+.2f", s["avg_win_pts"], s["avg_loss_pts"])
    logger.info("  Profit Factor      : %.2f", s["profit_factor"])
    logger.info("  Max Drawdown       : %.1f pts", s["max_drawdown_pts"])
    logger.info("  Sharpe (approx)    : %.2f", s["sharpe_approx"])
    logger.info("=" * 55)


def _empty_stats() -> dict:
    return {
        "net_points_total": 0.0, "avg_net_pts_session": 0.0,
        "n_trades": 0, "n_sessions": 0, "win_rate": 0.0,
        "avg_win_pts": 0.0, "avg_loss_pts": 0.0, "profit_factor": 0.0,
        "max_drawdown_pts": 0.0, "sharpe_approx": 0.0, "sessions": {},
    }


# ---------------------------------------------------------------------------
# Trade helpers
# ---------------------------------------------------------------------------

def _close_trade(trade: Trade, exit_price: float, exit_time: pd.Timestamp, reason: str) -> None:
    trade.exit_time   = exit_time
    trade.exit_price  = exit_price
    trade.exit_reason = reason
    trade.pnl_pts     = trade.direction * (exit_price - trade.entry_price)


def _force_close(trade: Trade, price: float, time: pd.Timestamp, reason: str) -> None:
    _close_trade(trade, price, time, reason)


# ---------------------------------------------------------------------------
# Reporting helper
# ---------------------------------------------------------------------------

def sessions_to_dataframe(stats: dict) -> pd.DataFrame:
    """Convert per-session stats to a tidy DataFrame for analysis."""
    rows = []
    for sess in stats.get("sessions", {}).values():
        rows.append({
            "session_date": sess.session_date,
            "net_points":   sess.net_points,
            "n_trades":     sess.n_trades,
            "win_rate":     sess.win_rate,
        })
    return pd.DataFrame(rows).sort_values("session_date").reset_index(drop=True)
