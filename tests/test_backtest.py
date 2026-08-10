"""Walk-forward window-splitting and OOS stitching tests, plus a small
end-to-end engine test on synthetic data (no network).
"""
import numpy as np
import pandas as pd

from purralpha.evaluation.walkforward import split_window
from purralpha.evaluation.metrics import compute_metrics
from purralpha.engine.engine import BacktestEngine

TRADING_DAYS = 252


def _calendar(n_days=8 * TRADING_DAYS, start="2017-01-01"):
    idx = pd.bdate_range(start=start, periods=n_days, freq="B")
    # strip holidays crudely: keep only 252 per year via month day check
    return pd.DatetimeIndex(idx)


def test_split_window_respects_lockbox():
    cal = _calendar()
    windows = split_window(cal, calib_years=3, oos_years=1, lockbox_years=2)
    assert len(windows) >= 1
    for w in windows:
        assert w.oos_end <= cal[-int(2 * TRADING_DAYS)]  # never into lockbox
        assert w.calibration_end < w.oos_start


def test_split_window_warmup_skipped():
    cal = _calendar()
    windows = split_window(cal, calib_years=3, oos_years=1, lockbox_years=0)
    first = windows[0].calibration_start
    assert first > cal[0]  # warmup skipped


def test_oos_equity_continuous():
    from purralpha.evaluation.runner import stitch_oos_equity
    from purralpha.evaluation.walkforward import WindowResult

    seg1 = pd.Series([100.0, 110.0, 120.0])
    seg2 = pd.Series([200.0, 210.0, 220.0])
    w1 = WindowResult(pd.Timestamp("2020"), pd.Timestamp("2021"),
                      pd.Timestamp("2022"), pd.Timestamp("2023"), None, equity=seg1)
    w2 = WindowResult(pd.Timestamp("2020"), pd.Timestamp("2021"),
                      pd.Timestamp("2023"), pd.Timestamp("2024"), None, equity=seg2)
    out = stitch_oos_equity([w1, w2])
    assert abs(out.iloc[0] - 100.0) < 1e-6
    # continuous: end of seg1 (120) == start of seg2 rebased
    assert abs(out.iloc[3] - 120.0) < 1e-6
    assert abs(out.iloc[-1] - 132.0) < 1e-6


def test_metrics_basic():
    eq = pd.Series(np.linspace(100, 200, 253), index=pd.bdate_range("2020-01-01", periods=253))
    m = compute_metrics(eq)
    assert m.total_return > 0.9
    assert m.cagr > 0
    assert m.max_drawdown <= 0


def _synthetic_market(n=300, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n)
    out = {}
    for sym in ["AAA", "BBB", "CCC"]:
        drift = {"AAA": 0.001, "BBB": 0.0005, "CCC": 0.0008}[sym]
        rets = rng.normal(drift, 0.02, n)
        close = 100 * np.cumprod(1 + rets)
        open_ = np.concatenate([[100], close[:-1]])
        high = np.maximum(open_, close) * 1.01
        low = np.minimum(open_, close) * 0.99
        vol = rng.integers(1_000_000, 5_000_000, n)
        df = pd.DataFrame({"open": open_, "high": high, "low": low,
                           "close": close, "volume": vol}, index=dates)
        df.index = df.index.tz_localize("UTC")
        out[sym] = df
    return out


def test_engine_runs_synthetic():
    daily = _synthetic_market()
    hourly = {s: d.resample("1h").ffill() for s, d in daily.items()}
    cfg = {
        "costs": {"commission_per_trade_usd": 9.95,
                  "slippage_bps_per_share_participation": 1.0,
                  "max_volume_participation": 0.02},
        "portfolio": {"initial_cash": 100_000, "max_positions": 8,
                      "max_weight_per_position": 0.12, "max_total_exposure": 0.95,
                      "cash_reserve_min": 0.05, "stop_loss_pct": 0.10,
                      "take_profit_pct": 0.30},
        "agents": {"trend": {"weight": 0.25, "sma_fast": 20, "sma_slow": 50},
                   "momentum": {"weight": 0.20, "lookback_days": 63},
                   "breakout": {"weight": 0.15, "lookback_days": 55, "entry_atr_mult": 1.0},
                   "relative_strength": {"weight": 0.15, "lookback_days": 120,
                                         "universe_size": 10},
                   "regime": {"weight": 0.15, "sma_short": 50, "sma_long": 200},
                   "volatility": {"weight": 0.10, "lookback_days": 20,
                                  "low_vol_percentile": 0.40, "high_vol_percentile": 0.80}},
        "portfolio_agent": {"buy_confidence_threshold": 0.55,
                            "target_weight_default": 0.08,
                            "stop_atr_mult": 2.0},
        "position_manager": {"add_if_momentum_and_trend_strong": True},
    }
    eng = BacktestEngine(daily, hourly, cfg)
    res = eng.run()
    assert len(res.equity_curve) > 0
    assert res.equity_curve.iloc[-1] > 0
    assert res.metrics.total_return != 0
