"""Market data: synthetic regime-switching price paths, leveraged-ETF derivation,
CSV loading, and a volatility-surface model used to price option chains.

Everything is deterministic given a seed, so backtests are reproducible and the
whole system runs offline with no market-data vendor or API key.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

TRADING_DAYS = 252


@dataclass(frozen=True)
class PriceSeries:
    symbol: str
    dates: list[date]
    closes: list[float]
    meta: dict[str, float | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.dates) != len(self.closes):
            raise ValueError("dates and closes must have equal length")
        if len(self.closes) < 2:
            raise ValueError("need at least 2 observations")
        if any(c <= 0 or not math.isfinite(c) for c in self.closes):
            raise ValueError("closes must be positive finite numbers")
        if any(b <= a for a, b in zip(self.dates, self.dates[1:], strict=False)):
            raise ValueError("dates must be strictly increasing")

    def __len__(self) -> int:
        return len(self.closes)

    def log_returns(self) -> np.ndarray:
        arr = np.asarray(self.closes, dtype=float)
        return np.diff(np.log(arr))


@dataclass(frozen=True)
class RegimeParams:
    """Two-state Markov regime model (calm / stressed)."""

    calm_drift: float = 0.12
    calm_vol: float = 0.16
    stress_drift: float = -0.25
    stress_vol: float = 0.40
    p_calm_to_stress: float = 0.02
    p_stress_to_calm: float = 0.10


def business_days(start: date, n: int) -> list[date]:
    out: list[date] = []
    d = start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def generate_underlying(
    *,
    symbol: str = "SYN",
    days: int = 504,
    start_price: float = 100.0,
    start_date: date = date(2022, 1, 3),
    seed: int = 7,
    regime: RegimeParams | None = None,
) -> PriceSeries:
    """Regime-switching GBM: produces vol clustering and drawdowns that a plain
    GBM lacks, which is exactly what stresses a short-premium strategy."""
    if days < 2:
        raise ValueError("days must be >= 2")
    rp = regime or RegimeParams()
    rng = np.random.default_rng(seed)
    dt = 1.0 / TRADING_DAYS
    state = 0
    prices = [start_price]
    stressed_days = 0
    for _ in range(days - 1):
        if state == 0 and rng.random() < rp.p_calm_to_stress:
            state = 1
        elif state == 1 and rng.random() < rp.p_stress_to_calm:
            state = 0
        stressed_days += state
        mu, sig = (rp.calm_drift, rp.calm_vol) if state == 0 else (rp.stress_drift, rp.stress_vol)
        shock = rng.standard_normal()
        prices.append(prices[-1] * math.exp((mu - 0.5 * sig * sig) * dt + sig * math.sqrt(dt) * shock))
    return PriceSeries(
        symbol=symbol,
        dates=business_days(start_date, days),
        closes=[round(p, 6) for p in prices],
        meta={"source": "synthetic", "seed": seed, "stressed_fraction": stressed_days / max(days - 1, 1)},
    )


def leveraged(
    series: PriceSeries, factor: float, *, expense_ratio: float = 0.0095, symbol: str | None = None
) -> PriceSeries:
    """Daily-rebalanced leveraged ETF. Reproduces volatility decay: in a choppy
    market a 3x fund loses value even if the underlying ends flat."""
    if factor == 0:
        raise ValueError("leverage factor must be non-zero")
    daily_fee = expense_ratio / TRADING_DAYS
    closes = [series.closes[0]]
    for prev, cur in zip(series.closes, series.closes[1:], strict=False):
        r = cur / prev - 1.0
        nxt = closes[-1] * max(1.0 + factor * r - daily_fee, 1e-6)
        closes.append(round(nxt, 6))
    return PriceSeries(
        symbol=symbol or f"{series.symbol}x{factor:g}",
        dates=list(series.dates),
        closes=closes,
        meta={**series.meta, "leverage": factor},
    )


def load_csv(text: str, symbol: str = "CSV") -> PriceSeries:
    """Parse `date,close` CSV (header required, ISO dates). Extra columns are ignored;
    an `adj_close` column is preferred over `close` when present."""
    reader = csv.DictReader(io.StringIO(text.strip()))
    if reader.fieldnames is None:
        raise ValueError("CSV is empty")
    fields = {f.strip().lower(): f for f in reader.fieldnames}
    if "date" not in fields:
        raise ValueError("CSV needs a 'date' column")
    col = fields.get("adj_close") or fields.get("close")
    if col is None:
        raise ValueError("CSV needs a 'close' or 'adj_close' column")
    rows: list[tuple[date, float]] = []
    for i, row in enumerate(reader, start=2):
        try:
            rows.append((date.fromisoformat(row[fields["date"]].strip()), float(row[col])))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"bad CSV row {i}: {exc}") from exc
    rows.sort(key=lambda r: r[0])
    return PriceSeries(symbol=symbol, dates=[r[0] for r in rows], closes=[r[1] for r in rows], meta={"source": "csv"})


@dataclass(frozen=True)
class VolSurfaceModel:
    """ATM implied vol = EWMA realised vol x variance-risk-premium multiplier,
    floored; a linear-in-log-moneyness skew makes OTM puts richer than calls."""

    ewma_lambda: float = 0.94
    vrp_multiplier: float = 1.15
    floor: float = 0.08
    cap: float = 2.5
    skew: float = 0.35  # IV increase per unit of ln(S/K)
    seed_vol: float = 0.25

    def atm_series(self, series: PriceSeries) -> list[float]:
        rets = series.log_returns()
        var = self.seed_vol**2 / TRADING_DAYS
        out = [self._clip(self.seed_vol * self.vrp_multiplier)]
        for r in rets:
            var = self.ewma_lambda * var + (1 - self.ewma_lambda) * float(r) ** 2
            out.append(self._clip(math.sqrt(var * TRADING_DAYS) * self.vrp_multiplier))
        return out

    def iv(self, atm_vol: float, spot: float, strike: float) -> float:
        return self._clip(atm_vol * (1.0 + self.skew * math.log(spot / strike)))

    def _clip(self, v: float) -> float:
        return min(max(v, self.floor), self.cap)


def realized_vol(series: PriceSeries) -> float:
    rets = series.log_returns()
    return float(np.std(rets, ddof=1) * math.sqrt(TRADING_DAYS)) if len(rets) > 1 else 0.0
