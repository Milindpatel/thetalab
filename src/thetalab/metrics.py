"""Performance and tail-risk statistics for an equity curve and a trade list."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TRADING_DAYS = 252


@dataclass(frozen=True)
class PerformanceReport:
    start_equity: float
    end_equity: float
    total_return: float
    cagr: float
    annual_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    max_drawdown_days: int
    calmar: float
    var_95: float  # 1-day historical VaR as a positive fraction of equity
    cvar_95: float
    num_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    expectancy: float
    benchmark_return: float
    benchmark_max_drawdown: float


def max_drawdown(values: list[float]) -> tuple[float, int]:
    """Return (max drawdown as positive fraction, longest underwater stretch in bars)."""
    peak = values[0]
    mdd = 0.0
    under = longest = 0
    for v in values:
        if v >= peak:
            peak = v
            under = 0
        else:
            under += 1
            longest = max(longest, under)
            mdd = max(mdd, (peak - v) / peak if peak > 0 else 0.0)
    return mdd, longest


def _safe(x: float) -> float:
    return round(x, 6) if math.isfinite(x) else 0.0


def compute_metrics(
    equity: list[float], benchmark: list[float], trade_pnls: list[float], risk_free: float = 0.0
) -> PerformanceReport:
    if len(equity) < 2:
        raise ValueError("need at least two equity points")
    eq = np.asarray(equity, dtype=float)
    if np.any(eq <= 0):
        # an account that blew up: clamp so returns stay defined
        eq = np.maximum(eq, 1e-9)
    rets = eq[1:] / eq[:-1] - 1.0
    years = len(eq) / TRADING_DAYS
    total = eq[-1] / eq[0] - 1.0
    cagr = (eq[-1] / eq[0]) ** (1 / years) - 1.0 if years > 0 else 0.0
    vol = float(np.std(rets, ddof=1)) * math.sqrt(TRADING_DAYS) if len(rets) > 1 else 0.0
    excess = rets - risk_free / TRADING_DAYS
    mean_ex = float(np.mean(excess)) * TRADING_DAYS
    sharpe = mean_ex / vol if vol > 0 else 0.0
    downside = excess[excess < 0]
    dd_dev = float(np.sqrt(np.mean(downside**2))) * math.sqrt(TRADING_DAYS) if len(downside) else 0.0
    sortino = mean_ex / dd_dev if dd_dev > 0 else 0.0
    mdd, mdd_days = max_drawdown(eq.tolist())
    calmar = cagr / mdd if mdd > 0 else 0.0
    var95 = float(-np.percentile(rets, 5)) if len(rets) else 0.0
    tail = rets[rets <= -var95] if len(rets) else rets
    cvar95 = float(-np.mean(tail)) if len(tail) else var95

    wins = [p for p in trade_pnls if p > 0]
    losses = [p for p in trade_pnls if p <= 0]
    n = len(trade_pnls)
    gross_loss = -sum(losses)
    profit_factor = sum(wins) / gross_loss if gross_loss > 0 else (float(len(wins)) if wins else 0.0)
    bmdd, _ = max_drawdown(benchmark) if benchmark else (0.0, 0)

    return PerformanceReport(
        start_equity=round(float(eq[0]), 2),
        end_equity=round(float(eq[-1]), 2),
        total_return=_safe(total),
        cagr=_safe(cagr),
        annual_vol=_safe(vol),
        sharpe=_safe(sharpe),
        sortino=_safe(sortino),
        max_drawdown=_safe(mdd),
        max_drawdown_days=mdd_days,
        calmar=_safe(calmar),
        var_95=_safe(max(var95, 0.0)),
        cvar_95=_safe(max(cvar95, 0.0)),
        num_trades=n,
        win_rate=_safe(len(wins) / n) if n else 0.0,
        avg_win=_safe(float(np.mean(wins))) if wins else 0.0,
        avg_loss=_safe(float(np.mean(losses))) if losses else 0.0,
        profit_factor=_safe(profit_factor),
        expectancy=_safe(sum(trade_pnls) / n) if n else 0.0,
        benchmark_return=_safe(benchmark[-1] / benchmark[0] - 1.0) if benchmark else 0.0,
        benchmark_max_drawdown=_safe(bmdd),
    )
