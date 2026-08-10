"""Shared portfolio primitives: Order and PortfolioState. Kept separate so
gate, position_manager, and engine don't form import cycles.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd


@dataclass
class Order:
    symbol: str
    timestamp: pd.Timestamp
    action: str  # ENTER_LONG / ADD / REDUCE / EXIT
    target_weight: float
    confidence: float
    reason_codes: List[str] = field(default_factory=list)
    shares_hint: int = 0  # explicit share count for sells (REDUCE/EXIT)


@dataclass
class PortfolioState:
    cash: float = 0.0
    positions: Dict[str, float] = field(default_factory=dict)  # symbol -> shares
    prices: Dict[str, float] = field(default_factory=dict)
    confidence: Dict[str, float] = field(default_factory=dict)
    entry_price: Dict[str, float] = field(default_factory=dict)
    history: Dict[pd.Timestamp, float] = field(default_factory=dict)

    def equity(self) -> float:
        val = self.cash + sum(sh * self.prices.get(s, 0.0) for s, sh in self.positions.items())
        return float(val)

    def exposure(self) -> float:
        eq = self.equity()
        if eq <= 0:
            return 0.0
        return float(sum(sh * self.prices.get(s, 0.0) for s, sh in self.positions.items()) / eq)
