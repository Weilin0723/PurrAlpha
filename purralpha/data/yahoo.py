"""Free OHLCV data layer (Yahoo Finance) with local parquet cache.

Downloads daily bars for decisions and 1h bars for execution simulation.
All timestamps are timezone-aware; bars are indexed by their OPEN time, so
the last completed bar at decision time T is the one that closed at T.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

log = logging.getLogger(__name__)

# Column names we standardize on across resolutions.
_COLS = ["open", "high", "low", "close", "volume"]


def _resample_1h_to_daily(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Synthesize daily bars from 1h bars (used as a validation cross-check)."""
    o = df_1h["open"].resample("1D").first()
    h = df_1h["high"].resample("1D").max()
    l = df_1h["low"].resample("1D").min()
    c = df_1h["close"].resample("1D").last()
    v = df_1h["volume"].resample("1D").sum()
    daily = pd.concat([o, h, l, c, v], axis=1)
    daily.columns = _COLS
    return daily.dropna()


class DataStore:
    """Caches yfinance bars under data/cache/<symbol>_<resolution>.parquet."""

    def __init__(self, cache_dir: Path, retries: int = 3, pause: float = 1.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.retries = retries
        self.pause = pause

    def _cache_path(self, symbol: str, resolution: str) -> Path:
        return self.cache_dir / f"{symbol}_{resolution}.parquet"

    def _load_cache(self, symbol: str, resolution: str) -> Optional[pd.DataFrame]:
        p = self._cache_path(symbol, resolution)
        if not p.exists():
            return None
        try:
            df = pd.read_parquet(p)
            return df
        except Exception:
            log.warning("corrupt cache %s; redownloading", p)
            p.unlink(missing_ok=True)
            return None

    def _download(self, symbol: str, resolution: str, start: str, end: str) -> pd.DataFrame:
        import yfinance as yf

        interval = "1h" if resolution == "1h" else "1d"
        for attempt in range(self.retries):
            try:
                df = yf.download(
                    symbol,
                    start=start,
                    end=end,
                    interval=interval,
                    auto_adjust=True,
                    progress=False,
                )
                # Without group_by, a single-symbol download returns a
                # (Price, Ticker) MultiIndex whose level 0 is the OHLCV field.
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df.columns = [str(c).lower() for c in df.columns]
                keep = [c for c in _COLS if c in df.columns]
                df = df[keep].copy()
                df.index = pd.to_datetime(df.index, utc=True)
                df.index.name = "timestamp"
                df = df.dropna()
                if len(df) == 0 or df.shape[1] == 0:
                    raise ValueError(f"empty data returned for {symbol} {resolution}")
                return df
            except Exception as e:  # noqa: BLE001
                log.warning("download %s %s attempt %s failed: %s", symbol, resolution, attempt + 1, e)
                time.sleep(self.pause * (attempt + 1))
        raise RuntimeError(f"failed to download {symbol} {resolution} after {self.retries} attempts")

    def _download_1h_sliced(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """1h data is only available for the trailing ~730 days, so fetch it in
        time slices from the most recent backwards, concatenating results.
        Slices Yahoo cannot serve (older than its retention) are skipped; the
        engine falls back to next-daily-open fills for those periods."""
        end_ts = pd.Timestamp(end, tz="UTC")
        start_ts = pd.Timestamp(start, tz="UTC")
        slices: List[pd.DataFrame] = []
        slice_end = end_ts
        # Walk backwards in <=700-day chunks (yfinance hard limit is 730d).
        while slice_end > start_ts:
            slice_start = slice_end - pd.Timedelta(days=700)
            if slice_start < start_ts:
                slice_start = start_ts
            try:
                df = self._download(symbol, "1h", str(slice_start.date()), str(slice_end.date()))
                if len(df):
                    slices.append(df)
            except RuntimeError:
                # Retention is contiguous: once a slice is unavailable, older
                # ones will be too, so stop probing further back.
                log.info("no 1h data for %s before %s (Yahoo retention ~730d); stopping",
                         symbol, slice_end.date())
                break
            slice_end = slice_start - pd.Timedelta(hours=1)
        if not slices:
            return pd.DataFrame(columns=_COLS)
        out = pd.concat(slices).sort_index()
        return out[~out.index.duplicated(keep="last")]

    def get(self, symbol: str, resolution: str, start: str, end: str) -> pd.DataFrame:
        """Return cached-or-fresh bars for [start, end) indexed by open time (UTC)."""
        cached = self._load_cache(symbol, resolution)
        need = (cached is None) or len(cached) == 0
        if not need:
            s = pd.Timestamp(start, tz="UTC")
            e = pd.Timestamp(end, tz="UTC")
            if resolution == "1h":
                # 1h data only exists for the trailing ~730 days, so a cache
                # reaching the requested end is considered complete; older
                # periods legitimately have no 1h bars (daily fallback used).
                need = cached.index[-1] < e - pd.Timedelta(days=7)
            else:
                need = cached.index[0] > s or cached.index[-1] < e
        if need:
            log.info("downloading %s %s (%s -> %s)", symbol, resolution, start, end)
            if resolution == "1h":
                df = self._download_1h_sliced(symbol, start, end)
            else:
                df = self._download(symbol, resolution, start, end)
            df.to_parquet(self._cache_path(symbol, resolution))
            return df
        return cached

    def load_daily(self, symbols, start: str, end: str) -> Dict[str, pd.DataFrame]:
        """Download all symbols' daily bars, aligned on a common UTC index."""
        out: Dict[str, pd.DataFrame] = {}
        for sym in symbols:
            df = self.get(sym, "1d", start, end)
            if len(df):
                out[sym] = df
            else:
                log.warning("no daily data for %s; skipping", sym)
        return out

    def load_1h(self, symbols, start: str, end: str) -> Dict[str, pd.DataFrame]:
        out: Dict[str, pd.DataFrame] = {}
        for sym in symbols:
            df = self.get(sym, "1h", start, end)
            if len(df):
                out[sym] = df
            else:
                log.warning("no 1h data for %s; skipping", sym)
        return out
