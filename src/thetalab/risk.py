"""Portfolio Greeks and spot x volatility scenario analysis for a book of
option legs and stock."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from . import pricing
from .pricing import OptionType


class Leg(BaseModel):
    instrument: str = Field(pattern="^(call|put|stock)$")
    quantity: float = Field(description="signed: negative = short. Contracts for options, shares for stock")
    strike: float | None = Field(None, gt=0)
    dte: int | None = Field(None, ge=0, le=1095)
    iv: float | None = Field(None, gt=0, le=5)

    @model_validator(mode="after")
    def _check(self) -> Leg:
        if self.quantity == 0:
            raise ValueError("quantity must be non-zero")
        if self.instrument != "stock" and (self.strike is None or self.dte is None or self.iv is None):
            raise ValueError("option legs need strike, dte and iv")
        return self


class Book(BaseModel):
    spot: float = Field(gt=0)
    rate: float = Field(0.04, ge=-0.05, le=0.25)
    multiplier: int = Field(100, ge=1)
    legs: list[Leg] = Field(min_length=1, max_length=50)


class BookGreeks(BaseModel):
    value: float
    delta_shares: float
    delta_dollars: float
    gamma_shares: float
    theta_per_day: float
    vega_per_point: float


def _leg_value(
    leg: Leg, spot: float, rate: float, mult: int, vol_shift: float = 0.0, days_forward: int = 0
) -> pricing.Greeks:
    if leg.instrument == "stock":
        return pricing.Greeks(spot, 1.0, 0.0, 0.0, 0.0, 0.0)
    assert leg.strike is not None and leg.dte is not None and leg.iv is not None
    t = max(leg.dte - days_forward, 0) / 365.0
    vol = max(leg.iv + vol_shift, 0.01)
    return pricing.greeks(OptionType(leg.instrument), spot, leg.strike, t, rate, vol)


def book_greeks(book: Book) -> BookGreeks:
    value = delta = gamma = theta = vega = 0.0
    for leg in book.legs:
        g = _leg_value(leg, book.spot, book.rate, book.multiplier)
        size = leg.quantity * (1 if leg.instrument == "stock" else book.multiplier)
        value += g.price * size
        delta += g.delta * size
        gamma += g.gamma * size
        theta += g.theta * size
        vega += g.vega * size
    return BookGreeks(
        value=round(value, 2),
        delta_shares=round(delta, 4),
        delta_dollars=round(delta * book.spot, 2),
        gamma_shares=round(gamma, 6),
        theta_per_day=round(theta, 2),
        vega_per_point=round(vega, 2),
    )


class ScenarioGrid(BaseModel):
    spot_shocks: list[float]
    vol_shocks: list[float]
    pnl: list[list[float]]  # pnl[vol_index][spot_index]
    worst: float
    best: float


def scenario_grid(
    book: Book,
    spot_shocks: list[float] | None = None,
    vol_shocks: list[float] | None = None,
    days_forward: int = 0,
) -> ScenarioGrid:
    """Full revaluation P&L across spot moves (fractions) and IV shifts (absolute)."""
    spot_shocks = spot_shocks or [-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2]
    vol_shocks = vol_shocks or [-0.1, 0.0, 0.1, 0.2, 0.4]
    if any(s <= -1 for s in spot_shocks):
        raise ValueError("spot shocks must be > -100%")
    base = book_greeks(book).value
    grid: list[list[float]] = []
    for dv in vol_shocks:
        row = []
        for ds in spot_shocks:
            s = book.spot * (1 + ds)
            v = 0.0
            for leg in book.legs:
                g = _leg_value(leg, s, book.rate, book.multiplier, dv, days_forward)
                v += g.price * leg.quantity * (1 if leg.instrument == "stock" else book.multiplier)
            row.append(round(v - base, 2))
        grid.append(row)
    flat = [x for r in grid for x in r]
    return ScenarioGrid(spot_shocks=spot_shocks, vol_shocks=vol_shocks, pnl=grid, worst=min(flat), best=max(flat))
