"""Tests for the execution simulator and fee model.

Fee model: $9.95 flat commission per fill (both legs), as specified.
"""
import pandas as pd

from purralpha.engine.execution import ExecutionSimulator
from purralpha.engine.portfolio_state import Order


def _order(action, symbol="AAPL", weight=0.1, conf=0.7, shares=0):
    return Order(symbol=symbol, timestamp=pd.Timestamp("2024-01-01"),
                 action=action, target_weight=weight, confidence=conf,
                 shares_hint=shares)


def test_buy_commission_applied():
    sim = ExecutionSimulator(commission_usd=9.95, slippage_bps_per_share_participation=1.0,
                             max_volume_participation=0.02)
    o = _order("ENTER_LONG", weight=0.1)
    fill = sim.fill(o, o.timestamp, price=100.0, volume=1_000_000, target_notional=10_000)
    assert fill is not None
    assert fill.fee == 9.95
    assert fill.shares == 100  # $10k notional / $100


def test_sell_uses_shares_hint():
    sim = ExecutionSimulator(commission_usd=9.95, slippage_bps_per_share_participation=1.0,
                             max_volume_participation=0.02)
    o = _order("EXIT", shares=-100)
    fill = sim.fill(o, o.timestamp, price=100.0, volume=1_000_000, target_notional=0,
                    shares_hint=-100)
    assert fill is not None
    assert fill.shares == 100
    assert fill.fee == 9.95


def test_volume_participation_cap():
    sim = ExecutionSimulator(commission_usd=9.95, slippage_bps_per_share_participation=1.0,
                             max_volume_participation=0.02)
    o = _order("ENTER_LONG", weight=0.9)
    # bar volume 1000 -> max 20 shares
    fill = sim.fill(o, o.timestamp, price=100.0, volume=1000, target_notional=90_000)
    assert fill is not None
    assert fill.shares <= 20
    assert fill.capped


def test_zero_volume_no_participation_cap():
    sim = ExecutionSimulator(commission_usd=9.95, slippage_bps_per_share_participation=1.0,
                             max_volume_participation=0.02)
    o = _order("ENTER_LONG", weight=0.1)
    fill = sim.fill(o, o.timestamp, price=100.0, volume=0.0, target_notional=10_000)
    assert fill is not None
    assert fill.shares == 100


def test_slippage_scales_with_participation():
    sim = ExecutionSimulator(commission_usd=9.95, slippage_bps_per_share_participation=10.0,
                             max_volume_participation=0.02)
    o = _order("ENTER_LONG", weight=0.1)
    # 10% participation -> 10 bps * 0.10 = 1 bps = 0.01% = 0.01 on $100
    fill = sim.fill(o, o.timestamp, price=100.0, volume=10_000, target_notional=10_000)
    # shares = 100, participation = 100/10000 = 0.01 -> slip = 100*10e-4*0.01 = 0.001
    assert abs(fill.price - 100.001) < 1e-6
