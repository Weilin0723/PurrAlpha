"""PawGate — the deterministic risk/validity gate.

Models propose; PawGate authorizes. It never decides whether a trade is
profitable, only whether it is legal, executable, and within risk policy.
Mirrors PurrCode's "models propose -> PawGate authorizes -> Claw executes".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List

from purralpha.engine.portfolio_state import PortfolioState, Order


class Verdict(str, Enum):
    APPROVED = "APPROVED"
    ADJUSTED = "ADJUSTED"  # allowed but with a constraint
    REJECTED = "REJECTED"


@dataclass
class GateDecision:
    verdict: Verdict
    adjusted_weight: float = 0.0
    reasons: List[str] = field(default_factory=list)


class PawGate:
    def __init__(self, config: dict):
        p = config.get("portfolio", {})
        self.max_positions = p.get("max_positions", 8)
        self.max_weight_per_position = p.get("max_weight_per_position", 0.12)
        self.max_total_exposure = p.get("max_total_exposure", 0.95)
        self.cash_reserve_min = p.get("cash_reserve_min", 0.05)

    def check(self, order: Order, st: PortfolioState) -> GateDecision:
        if order.action == "HOLD":
            return GateDecision(Verdict.APPROVED, 0.0, ["HOLD_OK"])

        if order.action in ("ENTER_LONG", "ADD"):
            return self._check_buy(order, st)
        if order.action in ("REDUCE", "EXIT"):
            # Reduces/Exits always allowed; they de-risk.
            return GateDecision(Verdict.APPROVED, 0.0, ["DE-RISK_ALLOWED"])
        return GateDecision(Verdict.REJECTED, 0.0, ["UNKNOWN_ACTION"])

    def _check_buy(self, order: Order, st: PortfolioState) -> GateDecision:
        reasons: List[str] = []
        # 1) position count
        held = len(st.positions)
        if held >= self.max_positions and order.symbol not in st.positions:
            return GateDecision(Verdict.REJECTED, 0.0, [f"MAX_POSITIONS_{held}"])
        # 2) weight cap
        target = min(order.target_weight, self.max_weight_per_position)
        if target < order.target_weight:
            reasons.append(f"WEIGHT_CAPPED_{self.max_weight_per_position:.2f}")
        # 3) exposure headroom
        eq = st.equity()
        if eq <= 0:
            return GateDecision(Verdict.REJECTED, 0.0, ["ZERO_EQUITY"])
        new_exposure = st.exposure() + target
        if new_exposure > self.max_total_exposure:
            headroom = self.max_total_exposure - st.exposure()
            if headroom <= 0:
                return GateDecision(Verdict.REJECTED, 0.0,
                                    [f"NO_EXPOSURE_HEADROOM_{st.exposure():.2f}"])
            target = min(target, headroom)
            reasons.append(f"EXPOSURE_CAPPED_{headroom:.2f}")
        # 4) cash reserve
        cost = target * eq
        cash = st.cash
        reserve = self.cash_reserve_min * eq
        if cost > cash - reserve:
            affordable = max(0.0, cash - reserve)
            if affordable <= 0:
                return GateDecision(Verdict.REJECTED, 0.0, ["CASH_RESERVE_VIOLATION"])
            target = min(target, affordable / eq)
            reasons.append(f"CASH_CAPPED_{target:.4f}")

        verdict = Verdict.ADJUSTED if reasons else Verdict.APPROVED
        return GateDecision(verdict, target, reasons)
