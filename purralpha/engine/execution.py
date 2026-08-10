"""1h execution simulation.

Fills an order at the first 1h bar strictly after the decision bar (no
lookahead), applying flat commission, volume-participation price impact, and a
hard participation cap so the strategy never assumes it traded more than a
small fraction of bar volume.

Buy side (ENTER_LONG/ADD): shares derived from target weight * equity.
Sell side (REDUCE/EXIT): shares passed explicitly by the position manager.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from purralpha.engine.portfolio_state import Order

BUY_ACTIONS = ("ENTER_LONG", "ADD")


@dataclass
class Fill:
    symbol: str
    timestamp: pd.Timestamp
    price: float
    shares: int
    fee: float
    capped: bool = False


class ExecutionSimulator:
    def __init__(
        self,
        commission_usd: float,
        slippage_bps_per_share_participation: float,
        max_volume_participation: float,
    ):
        self.commission_usd = commission_usd
        self.slip_bps = slippage_bps_per_share_participation  # bps per 1.0 participation
        self.max_part = max_volume_participation

    def fill(
        self,
        order: Order,
        decision_ts: pd.Timestamp,
        price: float,
        volume: float,
        target_notional: float,
        shares_hint: int | None = None,
    ) -> Fill | None:
        """Return the fill, or None if the order cannot be sized at all.

        `target_notional` is equity * target_weight for buys (used to derive
        share count) and `shares_hint` is used directly for sells.
        """
        if order.action in BUY_ACTIONS:
            shares = int(target_notional / price) if price > 0 else 0
        else:
            shares = abs(int(shares_hint)) if shares_hint else 0
        if shares <= 0:
            return None

        capped = False
        if volume > 0:
            max_shares = int(volume * self.max_part)
            if shares > max_shares:
                shares = max_shares
                capped = True
        if shares <= 0:
            return None

        participation = shares / volume if volume > 0 else 0.0
        is_buy = order.action in BUY_ACTIONS
        slip_frac = self.slip_bps * 1e-4 * participation
        fill_price = price * (1 + slip_frac) if is_buy else price * (1 - slip_frac)
        return Fill(
            symbol=order.symbol,
            timestamp=decision_ts,
            price=float(fill_price),
            shares=shares,
            fee=self.commission_usd,
            capped=capped,
        )
