"""Evidence agents. Each is a single independent signal source; none of them
owns trade intent (the Portfolio Agent does). Each emits a Proposal with a
confidence and reason codes, all computed from data available as of bar T.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from purralpha.agents import indicators as ind
from purralpha.agents.base import Action, BaseAgent, MarketView, Proposal, flat_proposal


def _norm(value: float, lo: float, hi: float) -> float:
    """Clamp `value` into [0, 1] over the [lo, hi] range."""
    if hi <= lo:
        return 0.5
    return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))


class TrendAgent(BaseAgent):
    """Price vs SMA and SMA slope. Reward intact uptrends, avoid breakdowns."""

    name = "trend"

    def __init__(self, weight: float, sma_fast: int, sma_slow: int):
        super().__init__(weight)
        self.sma_fast = sma_fast
        self.sma_slow = sma_slow

    def _state(self, d: pd.DataFrame) -> Proposal:
        c = d["close"]
        f = ind.sma(c, self.sma_fast)
        s = ind.sma(c, self.sma_slow)
        slope = f - f.shift(5)
        last = d.index[-1]
        if len(c) < self.sma_slow + 1 or not pd.notna(s.iloc[-1]):
            return flat_proposal_like(self.name, c.name, last)
        conf = _norm((f.iloc[-1] / s.iloc[-1] - 1.0) * 100, -3.0, 3.0)
        codes = []
        if f.iloc[-1] > s.iloc[-1]:
            codes.append("TREND_UP")
        if slope.iloc[-1] > 0:
            codes.append("SLOPE_UP")
        if f.iloc[-1] < s.iloc[-1]:
            codes.append("TREND_DOWN")
        action = Action.ENTER_LONG if conf >= 0.5 else Action.HOLD
        return Proposal(
            symbol=c.name, timestamp=last, action=action, target_weight=self.weight,
            confidence=conf, holding_horizon="medium", reason_codes=codes, agent=self.name,
        )

    def propose(self, view: MarketView) -> Proposal:
        d = view.daily
        if len(d) == 0:
            return flat_proposal_like(self.name, view.symbol, view.asof)
        return self._state(d)


class MomentumAgent(BaseAgent):
    """Trailing return over `lookback` days with a mild acceleration check.
    The engine blends this cross-sectionally with relative strength."""

    name = "momentum"

    def __init__(self, weight: float, lookback_days: int):
        super().__init__(weight)
        self.lookback = lookback_days

    def propose(self, view: MarketView) -> Proposal:
        d = view.daily
        c = d["close"]
        last = d.index[-1]
        if len(c) < self.lookback + 5:
            return flat_proposal_like(self.name, view.symbol, last)
        mom = ind.momentum(c, self.lookback).iloc[-1]
        accel = c.iloc[-1] / c.iloc[-self.lookback // 2] - 1.0
        conf = _norm(mom - 1.0, -0.25, 0.45)
        codes = ["MOMENTUM_POSITIVE" if mom > 1.0 else "MOMENTUM_NEGATIVE"]
        if accel > 0:
            codes.append("MOMENTUM_ACCELERATING")
        action = Action.ENTER_LONG if conf >= 0.5 else Action.HOLD
        return Proposal(
            symbol=view.symbol, timestamp=last, action=action, target_weight=self.weight,
            confidence=conf, holding_horizon="medium", reason_codes=codes, agent=self.name,
            evidence={"ret_63": float(mom - 1.0)},
        )


class BreakoutAgent(BaseAgent):
    """N-day high breakout validated by ATR: reward fresh 55d highs with
    reasonable expansion, not exhaustion gaps."""

    name = "breakout"

    def __init__(self, weight: float, lookback_days: int, entry_atr_mult: float):
        super().__init__(weight)
        self.lookback = lookback_days
        self.atr_mult = entry_atr_mult

    def propose(self, view: MarketView) -> Proposal:
        d = view.daily_for(view.symbol)
        last = d.index[-1]
        if len(d) < self.lookback + 2:
            return flat_proposal_like(self.name, view.symbol, last)
        h = d["high"]
        c = d["close"]
        prior_high = h.shift(1).rolling(self.lookback, min_periods=self.lookback).max()
        a = ind.atr(d["high"], d["low"], c, 14)
        if not pd.notna(prior_high.iloc[-1]) or not pd.notna(a.iloc[-1]):
            return flat_proposal_like(self.name, view.symbol, last)
        breakout = c.iloc[-1] > prior_high.iloc[-1]
        dist_from_high = (c.iloc[-1] - h.iloc[-1]) / a.iloc[-1]
        # Reward a clean close near the high; penalize a failed intraday pop.
        conf = _norm(dist_from_high, 0.0, self.atr_mult)
        if breakout:
            conf = conf * 0.5 + 0.5
        codes = ["BREAKOUT_HIGH" if breakout else "NO_BREAKOUT"]
        action = Action.ENTER_LONG if breakout and conf >= 0.5 else Action.HOLD
        return Proposal(
            symbol=view.symbol, timestamp=last, action=action, target_weight=self.weight,
            confidence=conf, holding_horizon="medium", reason_codes=codes, agent=self.name,
        )


class RelativeStrengthAgent(BaseAgent):
    """Cross-sectional percentile rank of trailing return across the universe."""

    name = "relative_strength"

    def __init__(self, weight: float, lookback_days: int, universe_size: int):
        super().__init__(weight)
        self.lookback = lookback_days
        self.universe_size = universe_size

    def propose(self, view: MarketView) -> Proposal:
        d = view.daily
        last = d.index[-1]
        if len(d) < self.lookback:
            return flat_proposal_like(self.name, view.symbol, last)
        close_panel = view.close_panel
        if close_panel is None or close_panel.shape[1] < 3:
            return flat_proposal_like(self.name, view.symbol, last)
        ranks = ind.relative_strength(close_panel, self.lookback)
        if view.symbol not in ranks.columns:
            return flat_proposal_like(self.name, view.symbol, last)
        r = ranks[view.symbol].iloc[-1]
        conf = _norm(r, 0.2, 0.9)
        codes = ["RELATIVE_STRENGTH_HIGH" if r >= 0.6 else "RELATIVE_STRENGTH_LOW"]
        action = Action.ENTER_LONG if conf >= 0.5 else Action.HOLD
        return Proposal(
            symbol=view.symbol, timestamp=last, action=action, target_weight=self.weight,
            confidence=conf, holding_horizon="medium", reason_codes=codes, agent=self.name,
            evidence={"rank": float(r)},
        )


class RegimeAgent(BaseAgent):
    """Broad regime (50/200 SMA). In bull regimes reward longs; in bear
    regimes recommend staying flat — this is a *risk* input to the gate."""

    name = "regime"

    def __init__(self, weight: float, sma_short: int, sma_long: int):
        super().__init__(weight)
        self.sma_short = sma_short
        self.sma_long = sma_long

    def _regime(self, close_panel: pd.DataFrame) -> tuple[float, str]:
        bench = close_panel.mean(axis=1)  # equal-weight proxy market
        s = ind.sma(bench, self.sma_short)
        l = ind.sma(bench, self.sma_long)
        if len(bench) < self.sma_long + 1 or not pd.notna(l.iloc[-1]):
            return 0.5, "UNKNOWN"
        if s.iloc[-1] > l.iloc[-1]:
            return 1.0, "BULL"
        return 0.0, "BEAR"

    def propose(self, view: MarketView) -> Proposal:
        close_panel = view.close_panel
        last = view.calendar[-1] if view.calendar is not None else view.daily.index[-1]
        if close_panel is None:
            return flat_proposal_like(self.name, view.symbol, last)
        reg, label = self._regime(close_panel)
        conf = reg
        action = Action.ENTER_LONG if reg >= 0.5 else Action.HOLD
        return Proposal(
            symbol=view.symbol, timestamp=last, action=action, target_weight=self.weight,
            confidence=conf, holding_horizon="long", reason_codes=[f"REGIME_{label}"],
            agent=self.name,
        )


class VolatilityAgent(BaseAgent):
    """Rank of realized vol over trailing `lookback`. High vol is a risk flag
    the gate uses to shrink position size; it never proposes entries."""

    name = "volatility"

    def __init__(self, weight: float, lookback_days: int, low_pct: float, high_pct: float):
        super().__init__(weight)
        self.lookback = lookback_days
        self.low_pct = low_pct
        self.high_pct = high_pct

    def propose(self, view: MarketView) -> Proposal:
        d = view.daily_for(view.symbol)
        last = d.index[-1]
        if len(d) < self.lookback:
            return flat_proposal_like(self.name, view.symbol, last)
        rets = d["close"].pct_change().rolling(self.lookback, min_periods=self.lookback).std()
        v = rets.iloc[-1]
        if not pd.notna(v):
            return flat_proposal_like(self.name, view.symbol, last)
        all_v = rets.dropna()
        if len(all_v) < 5:
            return flat_proposal_like(self.name, view.symbol, last)
        pct = float((all_v <= v).mean())
        conf = 1.0 - _norm(pct, self.low_pct, self.high_pct)  # low vol -> high conf
        codes = ["VOLATILITY_LOW" if pct < self.low_pct else
                 "VOLATILITY_HIGH" if pct > self.high_pct else "VOLATILITY_ACCEPTABLE"]
        return Proposal(
            symbol=view.symbol, timestamp=last, action=Action.HOLD, target_weight=self.weight,
            confidence=conf, holding_horizon="medium", reason_codes=codes, agent=self.name,
        )


class MeanReversionAgent(BaseAgent):
    """Z-score of close vs trailing mean. Weak positive signal on dips for the
    contrarian ablation arm; disabled by default in config."""

    name = "mean_reversion"

    def __init__(self, weight: float, lookback_days: int, z_enter: float):
        super().__init__(weight)
        self.lookback = lookback_days
        self.z_enter = z_enter

    def propose(self, view: MarketView) -> Proposal:
        d = view.daily_for(view.symbol)
        c = d["close"]
        last = d.index[-1]
        if len(c) < self.lookback:
            return flat_proposal_like(self.name, view.symbol, last)
        z = ind.zscore(c, self.lookback).iloc[-1]
        if not pd.notna(z):
            return flat_proposal_like(self.name, view.symbol, last)
        conf = _norm(-z, 0.0, 3.0)
        codes = ["MEAN_REVERSION_DIP" if z <= self.z_enter else "MEAN_REVERSION_NONE"]
        action = Action.ENTER_LONG if z <= self.z_enter else Action.HOLD
        return Proposal(
            symbol=view.symbol, timestamp=last, action=action, target_weight=self.weight,
            confidence=conf, holding_horizon="short", reason_codes=codes, agent=self.name,
        )


def flat_proposal_like(agent: str, symbol: str, ts: pd.Timestamp) -> Proposal:
    from purralpha.agents.base import flat_proposal

    p = flat_proposal(symbol, ts)
    p.agent = agent
    return p
