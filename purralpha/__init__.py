"""PurrAlpha — an autonomous multi-agent backtesting harness.

Agents propose trades from information visible as of bar T; PawGate validates
them against risk policy; the execution simulator fills them on 1h bars with
realistic fees/slippage; the Position Manager re-evaluates open positions every
bar. Evaluation is strictly out-of-sample via walk-forward + an untouched
final lockbox.
"""

__version__ = "0.1.0"
