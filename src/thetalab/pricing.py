"""Black-Scholes-Merton pricing, Greeks and implied-volatility solver.

Pure functions with no third-party dependencies so they are trivially testable
and safe to call in tight backtest loops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

SQRT_2PI = math.sqrt(2.0 * math.pi)
MIN_T = 1e-8  # years; avoids division by zero at expiry


class OptionType(StrEnum):
    CALL = "call"
    PUT = "put"


@dataclass(frozen=True, slots=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    theta: float  # per calendar day
    vega: float  # per 1 vol point (0.01)
    rho: float  # per 1 rate point (0.01)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI


def _validate(spot: float, strike: float, t: float, vol: float) -> None:
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    if t < 0:
        raise ValueError("time to expiry must be non-negative")
    if vol < 0:
        raise ValueError("volatility must be non-negative")


def _d1_d2(spot: float, strike: float, t: float, rate: float, vol: float, div: float) -> tuple[float, float]:
    sig_sqrt_t = vol * math.sqrt(t)
    d1 = (math.log(spot / strike) + (rate - div + 0.5 * vol * vol) * t) / sig_sqrt_t
    return d1, d1 - sig_sqrt_t


def intrinsic(kind: OptionType, spot: float, strike: float) -> float:
    return max(spot - strike, 0.0) if kind is OptionType.CALL else max(strike - spot, 0.0)


def price(
    kind: OptionType,
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    div: float = 0.0,
) -> float:
    """European option price under Black-Scholes-Merton."""
    _validate(spot, strike, t, vol)
    if t < MIN_T or vol == 0.0:
        fwd = spot * math.exp((rate - div) * t)
        disc = math.exp(-rate * t)
        return disc * intrinsic(kind, fwd, strike)
    d1, d2 = _d1_d2(spot, strike, t, rate, vol, div)
    df_r = math.exp(-rate * t)
    df_q = math.exp(-div * t)
    if kind is OptionType.CALL:
        return spot * df_q * norm_cdf(d1) - strike * df_r * norm_cdf(d2)
    return strike * df_r * norm_cdf(-d2) - spot * df_q * norm_cdf(-d1)


def greeks(
    kind: OptionType,
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    div: float = 0.0,
) -> Greeks:
    """Price and first-order Greeks (plus gamma)."""
    _validate(spot, strike, t, vol)
    p = price(kind, spot, strike, t, rate, vol, div)
    if t < MIN_T or vol == 0.0:
        itm = intrinsic(kind, spot, strike) > 0
        delta = (1.0 if kind is OptionType.CALL else -1.0) if itm else 0.0
        return Greeks(p, delta, 0.0, 0.0, 0.0, 0.0)

    d1, d2 = _d1_d2(spot, strike, t, rate, vol, div)
    sqrt_t = math.sqrt(t)
    df_r = math.exp(-rate * t)
    df_q = math.exp(-div * t)
    pdf_d1 = norm_pdf(d1)

    gamma = df_q * pdf_d1 / (spot * vol * sqrt_t)
    vega = spot * df_q * pdf_d1 * sqrt_t / 100.0
    common_theta = -(spot * df_q * pdf_d1 * vol) / (2.0 * sqrt_t)

    if kind is OptionType.CALL:
        delta = df_q * norm_cdf(d1)
        theta = common_theta - rate * strike * df_r * norm_cdf(d2) + div * spot * df_q * norm_cdf(d1)
        rho = strike * t * df_r * norm_cdf(d2) / 100.0
    else:
        delta = -df_q * norm_cdf(-d1)
        theta = common_theta + rate * strike * df_r * norm_cdf(-d2) - div * spot * df_q * norm_cdf(-d1)
        rho = -strike * t * df_r * norm_cdf(-d2) / 100.0

    return Greeks(p, delta, gamma, theta / 365.0, vega, rho)


def implied_vol(
    kind: OptionType,
    market_price: float,
    spot: float,
    strike: float,
    t: float,
    rate: float,
    div: float = 0.0,
    *,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> float:
    """Solve for implied volatility.

    Uses Newton-Raphson on vega with a bisection fallback, which keeps it robust
    for deep ITM/OTM options where vega collapses.
    """
    _validate(spot, strike, t, 0.0)
    if t < MIN_T:
        raise ValueError("cannot imply volatility at expiry")
    lo_bound = price(kind, spot, strike, t, rate, 0.0, div)
    hi_bound = spot * math.exp(-div * t) if kind is OptionType.CALL else strike * math.exp(-rate * t)
    if not (lo_bound - 1e-12 <= market_price < hi_bound):
        raise ValueError(f"price {market_price:.6f} outside no-arbitrage bounds [{lo_bound:.6f}, {hi_bound:.6f})")

    lo, hi = 1e-6, 5.0
    vol = 0.3
    for _ in range(max_iter):
        diff = price(kind, spot, strike, t, rate, vol, div) - market_price
        if abs(diff) < tol:
            return vol
        if diff > 0:
            hi = vol
        else:
            lo = vol
        vega = greeks(kind, spot, strike, t, rate, vol, div).vega * 100.0
        step_ok = vega > 1e-10
        candidate = vol - diff / vega if step_ok else -1.0
        vol = candidate if lo < candidate < hi else 0.5 * (lo + hi)
    return vol


def strike_for_delta(
    kind: OptionType,
    target_delta: float,
    spot: float,
    t: float,
    rate: float,
    vol: float,
    div: float = 0.0,
) -> float:
    """Closed-form strike that produces a target (signed) delta under BSM.

    For puts pass a negative target (e.g. -0.20).
    """
    if t < MIN_T or vol <= 0:
        raise ValueError("need positive time and vol")
    adj = target_delta * math.exp(div * t)
    if kind is OptionType.CALL:
        if not 0 < adj < 1:
            raise ValueError("call delta must be in (0, 1)")
        d1 = _inv_norm_cdf(adj)
    else:
        if not -1 < adj < 0:
            raise ValueError("put delta must be in (-1, 0)")
        d1 = _inv_norm_cdf(1.0 + adj)
    return spot * math.exp(-(d1 * vol * math.sqrt(t)) + (rate - div + 0.5 * vol * vol) * t)


def _inv_norm_cdf(p: float) -> float:
    """Acklam's rational approximation refined with one Halley step (|err| < 1e-12)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    plow = 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    elif p <= 1 - plow:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
        )
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    e = norm_cdf(x) - p
    u = e * SQRT_2PI * math.exp(0.5 * x * x)
    return x - u / (1 + 0.5 * x * u)
