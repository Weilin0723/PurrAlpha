"""Walk-forward validation with an untouched final lockbox.

Calibration windows are optimized only on data before their OOS window; every
OOS run is frozen. The last `lockbox_years` are withheld from ALL development
and only opened by run_final_evaluation (the "final holdout").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from purralpha.evaluation.metrics import Metrics


@dataclass
class WindowResult:
    calibration_start: pd.Timestamp
    calibration_end: pd.Timestamp
    oos_start: pd.Timestamp
    oos_end: pd.Timestamp
    metrics: Metrics
    params: dict = field(default_factory=dict)
    equity: Optional[pd.Series] = None


def split_window(calendar: pd.DatetimeIndex, calib_years: float, oos_years: float,
                 lockbox_years: float, warmup_days: int = 260) -> List[WindowResult]:
    """Return walk-forward window definitions.

    Positions are computed in *trading days* (positional on the calendar),
    not calendar days, so window boundaries land on actual session dates.
    The final lockbox is excluded from all development windows.
    """
    cal = pd.DatetimeIndex(sorted(calendar))
    if len(cal) < 260:
        return []

    calib_days = int(calib_years * 252)
    oos_days = int(oos_years * 252)
    lockbox_days = int(lockbox_years * 252)

    dev = cal
    if lockbox_days > 0:
        dev = cal[:-lockbox_days]
    if len(dev) < warmup_days + calib_days + oos_days + 2:
        return []

    start_pos = warmup_days  # skip warmup
    windows: List[WindowResult] = []
    while start_pos + calib_days + oos_days <= len(dev):
        calib_start = dev[start_pos]
        calib_end = dev[start_pos + calib_days - 1]
        oos_start = dev[start_pos + calib_days]
        oos_end = dev[start_pos + calib_days + oos_days - 1]
        windows.append(WindowResult(
            calibration_start=calib_start,
            calibration_end=calib_end,
            oos_start=oos_start,
            oos_end=oos_end,
            metrics=Metrics(),
        ))
        start_pos += oos_days  # non-overlapping slide

    return windows
