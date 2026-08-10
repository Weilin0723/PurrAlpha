"""PawGate risk/validity tests — the gate must constrain, never create, risk."""
import pandas as pd

from purralpha.engine.gate import PawGate, Verdict
from purralpha.engine.portfolio_state import Order, PortfolioState

CFG = {
    "portfolio": {
        "initial_cash": 100_000,
        "max_positions": 8,
        "max_weight_per_position": 0.12,
        "max_total_exposure": 0.95,
        "cash_reserve_min": 0.05,
    }
}


def _gate():
    return PawGate(CFG)


def _order(symbol, action, weight):
    return Order(symbol=symbol, timestamp=pd.Timestamp("2024-01-01"),
                 action=action, target_weight=weight, confidence=0.7)


def _state(cash=100_000, positions=None, prices=None):
    return PortfolioState(cash=cash, positions=positions or {},
                          prices=prices or {})


def test_oversize_weight_capped():
    g = _gate()
    o = _order("AAPL", "ENTER_LONG", 0.5)  # way over 12% cap
    d = g.check(o, _state())
    assert d.verdict == Verdict.ADJUSTED
    assert d.adjusted_weight <= 0.12


def test_exposure_headroom_enforced():
    g = _gate()
    # 90% already exposed
    st = _state(cash=10_000, positions={"AAPL": 100}, prices={"AAPL": 900})
    o = _order("MSFT", "ENTER_LONG", 0.12)
    d = g.check(o, st)
    assert d.verdict == Verdict.ADJUSTED
    assert d.adjusted_weight <= 0.05  # headroom = 0.95 - 0.90


def test_max_positions_rejects():
    g = _gate()
    positions = {s: 10 for s in "ABCDEFGH"}  # 8 held
    st = _state(cash=50_000, positions=positions, prices={s: 100 for s in "ABCDEFGH"})
    o = _order("Z", "ENTER_LONG", 0.1)
    d = g.check(o, st)
    assert d.verdict == Verdict.REJECTED


def test_reduce_exit_always_allowed():
    g = _gate()
    st = _state(cash=50_000, positions={"AAPL": 100}, prices={"AAPL": 500})
    assert g.check(_order("AAPL", "EXIT", 0.0), st).verdict == Verdict.APPROVED
    assert g.check(_order("AAPL", "REDUCE", 0.0), st).verdict == Verdict.APPROVED


def test_equity_zero_rejects():
    g = _gate()
    st = PortfolioState(cash=0)
    assert g.check(_order("AAPL", "ENTER_LONG", 0.1), st).verdict == Verdict.REJECTED
