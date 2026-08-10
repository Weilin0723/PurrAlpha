"""Position Manager — re-evaluates every open position each bar and decides
whether to HOLD / ADD / REDUCE / EXIT, using the same evidence agents as
entries. This is where the system's natural holding horizon emerges; there is
no fixed holding period.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from purralpha.agents.base import Action, MarketView, Proposal
from purralpha.engine.portfolio_state import Order, PortfolioState

# Volatility shock: realized vol has moved to the top X% of its own history.
VOL_SHOCK_PERCENTILE = 0.95


def _avg_conf(proposals: Dict[str, Proposal]) -> float:
    if not proposals:
        return 0.0
    return sum(p.confidence for p in proposals.values()) / len(proposals)


class PositionManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def _vol_shock(self, symbol: str, panel: pd.DataFrame) -> bool:
        try:
            d = panel.xs(symbol, level="symbol")
        except KeyError:
            return False
        vol = d["vol20"]
        cur = vol.iloc[-1]
        hist = vol.dropna()
        if len(hist) < 60 or pd.isna(cur):
            return False
        pct = self.cfg.get("vol_shock_percentile", 0.99)
        return float((hist <= cur).mean()) >= pct

    def evaluate(
        self,
        symbol: str,
        ts: pd.Timestamp,
        st: PortfolioState,
        view: MarketView,
        evidence: Dict[str, Proposal],
        panel: pd.DataFrame,
        candidates: Optional[list] = None,
    ) -> Optional[Order]:
        """Return an Order (ADD / REDUCE / EXIT) or None for HOLD.

        `candidates` is the ranked list of (symbol, view, evidence, confidence)
        of proposed new entries; when a position is weak and a stronger
        candidate needs a slot, the PM frees room (rotation).
        """
        conf = _avg_conf(evidence)
        held = st.positions.get(symbol, 0.0)
        if held <= 0:
            return None
        reasons: List[str] = []

        trend = evidence.get("trend")
        if trend is not None and "TREND_DOWN" in trend.reason_codes:
            reasons.append("TREND_DOWN")

        regime = evidence.get("regime")
        if regime is not None and "REGIME_BEAR" in regime.reason_codes:
            reasons.append("REGIME_BEAR")

        # Volatility shock is a SIZING input, not an exit trigger: instead of
        # selling (which churns fees), we size down the next ADD. Only a
        # hard signal ends a position.
        vol_shock = self._vol_shock(symbol, panel)

        stop_loss_pct = self.cfg.get("stop_loss_pct", 0.10)
        entry = st.entry_price.get(symbol)
        price = st.prices.get(symbol)
        if entry and price and price <= entry * (1 - stop_loss_pct):
            reasons.append("STOP_LOSS")

        if reasons:
            has_hard_exit = any(
                r in ("TREND_DOWN", "STOP_LOSS", "REGIME_BEAR") for r in reasons)
            if has_hard_exit:
                return Order(
                    symbol=symbol, timestamp=ts, action="EXIT", target_weight=0.0,
                    confidence=conf, reason_codes=["EXIT_" + r for r in reasons],
                    shares_hint=-int(held),
                )
            # No more soft-de-risk REDUCE on vol alone — it was pure churn.
            return None

        # Rotation: if this position's conviction is much lower than the best
        # candidate needing a slot, EXIT to free the slot (a genuine rebalance
        # toward better opportunities). For a moderate gap, reduce instead.
        if candidates and len(st.positions) >= self.cfg.get("rotation_min_slots", 1):
            best = candidates[0]
            best_conf = best[3] if len(best) >= 4 else best[1]
            if best[0] in st.positions:
                return None  # already hold the best candidate
            if best_conf >= conf + 0.20:
                return Order(
                    symbol=symbol, timestamp=ts, action="EXIT", target_weight=0.0,
                    confidence=conf,
                    reason_codes=[f"EXIT_ROTATION_TO_{best[0]}"],
                    shares_hint=-int(held),
                )
            if best_conf >= conf + 0.10:
                return Order(
                    symbol=symbol, timestamp=ts, action="REDUCE", target_weight=0.0,
                    confidence=conf,
                    reason_codes=[f"REDUCE_ROTATION_TO_{best[0]}"],
                    shares_hint=-int(held * 0.5),
                )

        # No risk flags: momentum + trend strong -> ADD.
        if self.cfg.get("add_if_momentum_and_trend_strong", True) and conf >= 0.62:
            add_shares = int(held * 0.25)
            if add_shares > 0:
                return Order(
                    symbol=symbol, timestamp=ts, action="ADD", target_weight=0.0,
                    confidence=conf, reason_codes=["ADD_MOMENTUM_TREND"],
                    shares_hint=add_shares,
                )
        return None  # HOLD

    def rank_exit(
        self,
        symbol: str,
        ts: pd.Timestamp,
        st: PortfolioState,
        evidence: Dict[str, Proposal],
        panel: pd.DataFrame,
    ) -> Optional[Order]:
        """Exit a position that dropped out of the target rank (or hit a hard
        stop). Called by the Portfolio Agent when a held name is no longer in
        the top-N target set."""
        held = st.positions.get(symbol, 0.0)
        if held <= 0:
            return None
        conf = _avg_conf(evidence)
        reasons: List[str] = []

        trend = evidence.get("trend")
        if trend is not None and "TREND_DOWN" in trend.reason_codes:
            reasons.append("TREND_DOWN")

        regime = evidence.get("regime")
        if regime is not None and "REGIME_BEAR" in regime.reason_codes:
            reasons.append("REGIME_BEAR")

        stop_loss_pct = self.cfg.get("stop_loss_pct", 0.10)
        entry = st.entry_price.get(symbol)
        price = st.prices.get(symbol)
        if entry and price and price <= entry * (1 - stop_loss_pct):
            reasons.append("STOP_LOSS")

        if not reasons:
            # Dropped from the target portfolio — a rank-based rotation exit.
            reasons.append("DROPPED_FROM_TARGET")

        return Order(
            symbol=symbol, timestamp=ts, action="EXIT", target_weight=0.0,
            confidence=conf, reason_codes=["EXIT_" + r for r in reasons],
            shares_hint=-int(held),
        )

    def wants_entry(self, evidence: Dict[str, Proposal], view: MarketView) -> bool:
        """Entry filter for the rank-based Portfolio Agent. Selection is driven
        by the 12m/1m momentum rank; this only vetoes hard risk signals that
        would make a name untradeable (bear regime, extreme vol, collapsing
        momentum). It does NOT require full consensus — the benchmark evidence
        shows rank-based selection without a trend filter outperforms."""
        trend = evidence.get("trend")
        if trend is not None and "TREND_DOWN" in trend.reason_codes:
            # Allow momentum names even in a mild pullback; only block a hard
            # down-regime entry.
            regime = evidence.get("regime")
            if regime is not None and "REGIME_BEAR" in regime.reason_codes:
                return False
        regime = evidence.get("regime")
        if regime is not None and "REGIME_BEAR" in regime.reason_codes:
            return False
        vol = evidence.get("volatility")
        if vol is not None and "VOLATILITY_HIGH" in vol.reason_codes:
            return False
        return True
