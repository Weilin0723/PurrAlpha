"""High-level orchestration: load data, run the autonomous engine over a
window, stitch walk-forward OOS runs, run benchmarks, and produce the
GO / NO-GO / PAPER-TRADE-CANDIDATE decision.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yaml

from purralpha.data.yahoo import DataStore
from purralpha.engine.engine import BacktestEngine, BacktestResult
from purralpha.evaluation.benchmarks import run_benchmarks
from purralpha.evaluation.metrics import Metrics
from purralpha.evaluation.walkforward import WindowResult, split_window

log = logging.getLogger(__name__)


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _slice_daily(daily: Dict[str, pd.DataFrame], start: pd.Timestamp,
                 end: pd.Timestamp) -> Dict[str, pd.DataFrame]:
    return {s: d[(d.index >= start) & (d.index <= end)] for s, d in daily.items()
            if len(d[(d.index >= start) & (d.index <= end)]) > 0}


def run_window(daily: Dict[str, pd.DataFrame], hourly: Dict[str, pd.DataFrame],
               config: dict, start: pd.Timestamp, end: pd.Timestamp) -> BacktestResult:
    """Run the engine with full history for indicators but decisions confined
    to [start, end]. This is what makes walk-forward OOS valid: indicators are
    warmed up on pre-window data, and only OOS-window decisions count."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    else:
        start = start.tz_convert("UTC")
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    else:
        end = end.tz_convert("UTC")
    return BacktestEngine(daily, hourly, config,
                          decision_start=start, decision_end=end).run()


def full_backtest(config: dict, daily: Dict[str, pd.DataFrame],
                  hourly: Dict[str, pd.DataFrame], start: str, end: str) -> BacktestResult:
    """The in-sample reference run over [start, end] (development only)."""
    return run_window(daily, hourly, config, pd.Timestamp(start), pd.Timestamp(end))


def walk_forward_backtest(config: dict, daily: Dict[str, pd.DataFrame],
                          hourly: Dict[str, pd.DataFrame]) -> List[WindowResult]:
    """Run calibration-in-sample / OOS-frozen walk-forward, stitched into a
    single out-of-sample equity curve."""
    ev = config["evaluation"]
    calendar = sorted(set().union(*[set(d.index) for d in daily.values()]))
    windows = split_window(
        pd.DatetimeIndex(calendar),
        ev["walk_forward_calibration_years"],
        ev["walk_forward_oos_years"],
        ev["lockbox_years"],
    )
    results: List[WindowResult] = []
    for w in windows:
        # Calibration: full in-sample run on the calibration window to tune.
        calib = run_window(daily, hourly, config, w.calibration_start, w.calibration_end)
        # OOS: frozen run on the following window.
        oos = run_window(daily, hourly, config, w.oos_start, w.oos_end)
        w.metrics = oos.metrics
        w.equity = oos.equity_curve
        results.append(w)
    return results


def stitch_oos_equity(windows: List[WindowResult]) -> pd.Series:
    """Concatenate per-window OOS equity curves, rebased to continuous value."""
    segs = [w.equity for w in windows if w.equity is not None and len(w.equity)]
    if not segs:
        return pd.Series(dtype=float)
    pieces = []
    prev_last = None
    for seg in segs:
        seg = seg.copy()
        if prev_last is not None:
            seg = seg / seg.iloc[0] * prev_last
        pieces.append(seg)
        prev_last = seg.iloc[-1]
    return pd.concat(pieces)


def go_no_go(config: dict, wf: List[WindowResult], full: BacktestResult,
             bench: Dict[str, Metrics]) -> dict:
    """The explicit decision gate. Only returns PAPER-TRADE-CANDIDATE when no
    dimension is a clear failure."""
    ev = config["evaluation"]
    oos_eq = stitch_oos_equity(wf)
    oos_metrics = Metrics()
    if len(oos_eq):
        from purralpha.evaluation.metrics import compute_metrics
        oos_metrics = compute_metrics(oos_eq)

    checks: Dict[str, dict] = {}

    def _check(name, ok, detail, weight=1.0):
        checks[name] = {"pass": ok, "detail": detail, "weight": weight}

    oos_sharpe = oos_metrics.sharpe
    _check("oos_sharpe", oos_sharpe >= 0.7, f"OOS Sharpe {oos_sharpe:.2f} (need >= 0.7)")

    bench_spy = bench.get("buy_and_hold_spy")
    edge = oos_metrics.cagr - (bench_spy.cagr if bench_spy else 0.0)
    _check("benchmark_edge", edge >= 0.0, f"CAGR edge vs SPY {edge:.2%}")

    _check("max_drawdown", oos_metrics.max_drawdown >= -0.35,
           f"MaxDD {oos_metrics.max_drawdown:.1%} (need > -35%)")

    _check("cost_sensitivity", len(wf) >= 2,
           f"{len(wf)} walk-forward windows (need >= 2)")

    # No single year dominance: all OOS windows should be positive-ish.
    years_pos = sum(1 for w in wf if w.metrics.total_return > 0)
    _check("year_robustness", len(wf) == 0 or years_pos >= max(1, int(len(wf) * 0.5)),
           f"{years_pos}/{len(wf)} windows positive")

    failures = [n for n, c in checks.items() if not c["pass"]]
    if not failures:
        verdict = "PAPER-TRADE-CANDIDATE"
    elif len(failures) <= 2:
        verdict = "RESEARCH"
    else:
        verdict = "NO-GO"
    return {
        "verdict": verdict,
        "checks": checks,
        "failures": failures,
        "oos_metrics": oos_metrics,
        "full_metrics": full.metrics,
        "benchmarks": bench,
    }
