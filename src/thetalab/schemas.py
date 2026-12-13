"""HTTP request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .marketdata import PriceSeries, RegimeParams, generate_underlying, leveraged, load_csv
from .risk import Book
from .strategy import StrategyConfig

MAX_CSV_BYTES = 2_000_000


class DataSpec(BaseModel):
    source: Literal["synthetic", "csv"] = "synthetic"
    symbol: str = Field("SYN", min_length=1, max_length=16, pattern=r"^[A-Za-z0-9._-]+$")
    days: int = Field(756, ge=30, le=5040)
    seed: int = Field(7, ge=0, le=2**31 - 1)
    start_price: float = Field(100.0, gt=0, le=1e6)
    leverage: float = Field(1.0, ge=-3, le=3, description="daily-rebalanced leverage applied to the path")
    calm_vol: float = Field(0.16, gt=0, le=2)
    stress_vol: float = Field(0.40, gt=0, le=3)
    csv: str | None = Field(None, max_length=MAX_CSV_BYTES)

    @model_validator(mode="after")
    def _check(self) -> DataSpec:
        if self.source == "csv" and not self.csv:
            raise ValueError("csv content is required when source='csv'")
        if self.leverage == 0:
            raise ValueError("leverage must be non-zero")
        return self

    def build(self) -> PriceSeries:
        if self.source == "csv":
            assert self.csv is not None
            series = load_csv(self.csv, symbol=self.symbol)
        else:
            regime = RegimeParams(calm_vol=self.calm_vol, stress_vol=self.stress_vol)
            series = generate_underlying(
                symbol=self.symbol, days=self.days, start_price=self.start_price, seed=self.seed, regime=regime
            )
        if self.leverage != 1:
            series = leveraged(series, self.leverage, symbol=f"{self.symbol}x{self.leverage:g}")
        return series


class BacktestRequest(BaseModel):
    data: DataSpec = Field(default_factory=lambda: DataSpec())
    strategy: StrategyConfig = Field(default_factory=lambda: StrategyConfig())
    initial_capital: float = Field(100_000.0, ge=1_000, le=1e9)
    label: str | None = Field(None, max_length=120)


class BacktestSummary(BaseModel):
    id: str
    status: str
    label: str | None
    created_at: datetime
    finished_at: datetime | None
    attempts: int
    error: str | None = None
    metrics: dict[str, float | int] | None = None


class BacktestDetail(BacktestSummary):
    request: dict[str, object]
    result: dict[str, object] | None = None


class OptionPriceRequest(BaseModel):
    kind: Literal["call", "put"]
    spot: float = Field(gt=0)
    strike: float = Field(gt=0)
    dte: int = Field(ge=0, le=1095)
    iv: float = Field(gt=0, le=5)
    rate: float = Field(0.04, ge=-0.05, le=0.25)
    dividend_yield: float = Field(0.0, ge=0, le=0.25)


class ImpliedVolRequest(BaseModel):
    kind: Literal["call", "put"]
    price: float = Field(gt=0)
    spot: float = Field(gt=0)
    strike: float = Field(gt=0)
    dte: int = Field(ge=1, le=1095)
    rate: float = Field(0.04, ge=-0.05, le=0.25)


class ScenarioRequest(BaseModel):
    book: Book
    spot_shocks: list[float] | None = Field(None, min_length=1, max_length=25)
    vol_shocks: list[float] | None = Field(None, min_length=1, max_length=15)
    days_forward: int = Field(0, ge=0, le=365)


class SweepRequest(BaseModel):
    data: DataSpec = Field(default_factory=lambda: DataSpec())
    base: StrategyConfig = Field(default_factory=lambda: StrategyConfig())
    put_deltas: list[float] = Field(default_factory=lambda: [0.10, 0.16, 0.25, 0.35], min_length=1, max_length=8)
    dtes: list[int] = Field(default_factory=lambda: [14, 30, 45], min_length=1, max_length=8)
    initial_capital: float = Field(100_000.0, ge=1_000, le=1e9)

    @model_validator(mode="after")
    def _limit(self) -> SweepRequest:
        if len(self.put_deltas) * len(self.dtes) > 36:
            raise ValueError("sweep is limited to 36 combinations")
        return self
