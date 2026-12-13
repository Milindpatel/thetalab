"""Strategy configuration. Validated with Pydantic so the same model is used by
the engine, the CLI (JSON config files) and the HTTP API."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class StrategyKind(StrEnum):
    SHORT_PUT = "short_put"  # cash-secured put, cash-settled on assignment
    WHEEL = "wheel"  # puts until assigned, then covered calls until called away


class StrategyConfig(BaseModel):
    kind: StrategyKind = StrategyKind.SHORT_PUT
    put_delta: float = Field(0.20, gt=0.01, lt=0.6, description="absolute delta of the short put")
    call_delta: float = Field(0.25, gt=0.01, lt=0.6, description="delta of covered calls (wheel only)")
    dte: int = Field(30, ge=1, le=365, description="calendar days to expiry at entry")
    profit_take: float | None = Field(0.5, gt=0, le=1, description="close after capturing this fraction of credit")
    stop_loss_multiple: float | None = Field(
        2.5, gt=1, description="close when option mark reaches this multiple of the entry credit"
    )
    roll_dte: int = Field(0, ge=0, description="close when this many calendar days remain (0 = hold to expiry)")
    allocation: float = Field(0.8, gt=0, le=1, description="fraction of equity used as cash-secured collateral")
    min_entry_iv: float | None = Field(None, ge=0, description="only sell when ATM IV is at least this")
    max_entry_iv: float | None = Field(None, gt=0, description="skip entries when ATM IV exceeds this (crash filter)")
    commission_per_contract: float = Field(0.65, ge=0)
    slippage: float = Field(0.03, ge=0, lt=0.5, description="fraction of mid lost on each fill")
    strike_step: float = Field(0.5, gt=0)
    risk_free_rate: float = Field(0.04, ge=-0.05, le=0.25)
    contract_multiplier: int = Field(100, ge=1)

    @model_validator(mode="after")
    def _check(self) -> StrategyConfig:
        if self.min_entry_iv is not None and self.max_entry_iv is not None and self.min_entry_iv >= self.max_entry_iv:
            raise ValueError("min_entry_iv must be below max_entry_iv")
        if self.roll_dte >= self.dte:
            raise ValueError("roll_dte must be smaller than dte")
        return self
