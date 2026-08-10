#!/usr/bin/env python3
"""PurrAlpha CLI — the command you run to see the autonomous system trade.

Example:
    purralpha --config config/config.yaml --start 2017-01-01 --end 2026-08-01
    purralpha --walk-forward            # out-of-sample stitch + Go/No-Go
    purralpha --final-evaluation        # open the untouched lockbox once
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from purralpha.data.yahoo import DataStore
from purralpha.evaluation.benchmarks import run_benchmarks
from purralpha.evaluation.metrics import compute_metrics
from purralpha.evaluation.runner import (
    full_backtest,
    go_no_go,
    load_config,
    stitch_oos_equity,
    walk_forward_backtest,
)

log = logging.getLogger("purralpha")


def _print_metrics(title: str, m) -> None:
    print(f"\n=== {title} ===")
    print(f"  Period      : {m.start} -> {m.end}")
    print(f"  Total return: {m.total_return:8.2%}")
    print(f"  CAGR        : {m.cagr:8.2%}")
    print(f"  Sharpe      : {m.sharpe:8.2f}")
    print(f"  Sortino     : {m.sortino:8.2f}")
    print(f"  Max DD      : {m.max_drawdown:8.2%}")
    print(f"  Calmar      : {m.calmar:8.2f}")
    print(f"  Volatility  : {m.volatility:8.2%}")


def _print_benchmarks(bench) -> None:
    print("\n=== Benchmarks (simple baselines, same costs) ===")
    print(f"  {'benchmark':<24} {'CAGR':>8} {'Sharpe':>8} {'MaxDD':>8}")
    for name, m in bench.items():
        print(f"  {name:<24} {m.cagr:8.2%} {m.sharpe:8.2f} {m.max_drawdown:8.2%}")


def _print_trades(ledger: pd.DataFrame, equity: pd.Series) -> None:
    if ledger is None or len(ledger) == 0:
        print("\n  (no trades)")
        return
    fills = ledger[ledger["shares"] > 0].copy()
    if len(fills) == 0:
        print("\n  (no filled trades)")
        return
    fills = fills.sort_values("timestamp")
    print(f"\n=== Trade ledger ({len(fills)} fills) ===")
    for _, r in fills.iterrows():
        print(
            f"  {r['timestamp'].date()} {r['action']:<10} {r['symbol']:<6} "
            f"{r['shares']:>6} sh @ {r['price']:>8.2f} fee ${r['fee']:.2f} "
            f"gate={r['gate']:<8} conf={r['confidence']:.2f} "
            f"why={','.join(r['reason_codes'][:4])}"
        )


def _print_go_no_go(decision: dict) -> None:
    print("\n=== GO / NO-GO GATE ===")
    print(f"  DECISION: {decision['verdict']}")
    for name, c in decision["checks"].items():
        mark = "PASS" if c["pass"] else "FAIL"
        print(f"  [{mark}] {name:<22} {c['detail']}")
    if decision["verdict"] == "PAPER-TRADE-CANDIDATE":
        print("  -> Next step: forward shadow/paper trading (historical backtest")
        print("     only validated the simulation; paper trading validates it vs reality).")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--start", default="2017-01-01", help="backtest start (inclusive)")
    parser.add_argument("--end", default="2026-08-01", help="backtest end (inclusive)")
    parser.add_argument("--walk-forward", action="store_true",
                        help="run calibration/OOS walk-forward + Go/No-Go gate")
    parser.add_argument("--final-evaluation", action="store_true",
                        help="run ONLY on the untouched final lockbox")
    parser.add_argument("--trades", action="store_true",
                        help="print the full trade ledger with reasons")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--no-download", action="store_true",
                        help="fail instead of downloading (use cached parquet)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    cfg = load_config(Path(args.config))
    data_cfg = cfg["data"]
    store = DataStore(Path(args.cache_dir))

    if args.no_download:
        # Use whatever is cached; fail loudly if missing.
        from pathlib import Path as _P
        cache = _P(args.cache_dir)
        missing = [s for s in data_cfg["symbols"] + [data_cfg["benchmark_symbol"]]
                   if not (cache / f"{s}_1d.parquet").exists()]
        if missing:
            log.error("--no-download but missing cache for: %s", missing)
            return 2

    log.info("downloading daily bars...")
    daily = store.load_daily(data_cfg["symbols"], args.start, args.end)
    log.info("downloading 1h bars...")
    hourly = store.load_1h(data_cfg["symbols"], args.start, args.end)
    # ensure benchmark symbols are in the close panel for benchmarks
    for bsym in [data_cfg["benchmark_symbol"], "QQQ"]:
        if bsym not in daily:
            daily[bsym] = store.get(bsym, "1d", args.start, args.end)

    close_panel = pd.concat(
        {s: d["close"] for s, d in daily.items()}, axis=1).sort_index()

    if args.final_evaluation:
        ev = cfg["evaluation"]
        end = pd.Timestamp(args.end)
        lockbox_start = end - pd.Timedelta(days=int(ev["lockbox_years"] * 365.25))
        print(f"\n>>> FINAL LOCKBOX evaluation {lockbox_start.date()} -> {end.date()}")
        res = full_backtest(cfg, daily, hourly, str(lockbox_start.date()), args.end)
        _print_metrics("FINAL LOCKBOX (untouched holdout)", res.metrics)
        if args.trades:
            _print_trades(res.ledger, res.equity_curve)
        return 0

    if args.walk_forward:
        wf = walk_forward_backtest(cfg, daily, hourly)
        if not wf:
            log.error("not enough data for walk-forward; widen the window")
            return 1
        full = full_backtest(cfg, daily, hourly, args.start, args.end)
        bench = run_benchmarks(close_panel)
        oos_eq = stitch_oos_equity(wf)
        oos_m = compute_metrics(oos_eq)
        _print_metrics("FULL BACKTEST (in-sample, development)", full.metrics)
        _print_metrics("WALK-FORWARD OOS (stitched, frozen)", oos_m)
        _print_benchmarks(bench)
        print("\n=== Walk-forward windows ===")
        for w in wf:
            print(f"  calib {w.calibration_start.date()} -> {w.calibration_end.date()} | "
                  f"OOS {w.oos_start.date()} -> {w.oos_end.date()} | "
                  f"ret={w.metrics.total_return:.2%} sharpe={w.metrics.sharpe:.2f}")
        decision = go_no_go(cfg, wf, full, bench)
        _print_go_no_go(decision)
        if args.trades:
            _print_trades(full.ledger, full.equity_curve)
        return 0

    # Plain single backtest
    res = full_backtest(cfg, daily, hourly, args.start, args.end)
    _print_metrics("FULL BACKTEST", res.metrics)
    _print_benchmarks(run_benchmarks(close_panel))
    if args.trades:
        _print_trades(res.ledger, res.equity_curve)
    return 0


if __name__ == "__main__":
    sys.exit(main())
