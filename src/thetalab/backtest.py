"""Event-driven, day-by-day options backtester.

Each day the engine marks open options to a model surface, applies exit rules
(profit-take, stop-loss, roll window, expiry/assignment) and then looks for a new
entry. All fills pay slippage and commission. The engine is a pure function of
(series, config, vol model) -> result, which keeps it deterministic and easy to
test and lets the worker run it out-of-process.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

from . import pricing
from .marketdata import PriceSeries, VolSurfaceModel
from .metrics import PerformanceReport, compute_metrics
from .pricing import OptionType
from .strategy import StrategyConfig, StrategyKind


@dataclass
class OpenOption:
    kind: OptionType
    strike: float
    expiry: date
    contracts: int
    entry_date: date
    entry_price: float  # per-share credit received (after slippage)
    entry_spot: float
    entry_iv: float
    last_mark: float = 0.0


@dataclass(frozen=True)
class Trade:
    kind: str
    strike: float
    contracts: int
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    entry_spot: float
    exit_spot: float
    entry_iv: float
    pnl: float
    exit_reason: str
    days_held: int


@dataclass(frozen=True)
class EquityPoint:
    date: str
    equity: float
    benchmark: float
    spot: float
    atm_iv: float
    delta_dollars: float


@dataclass
class BacktestResult:
    symbol: str
    config: dict[str, object]
    equity_curve: list[EquityPoint]
    trades: list[Trade]
    metrics: PerformanceReport
    events: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "config": self.config,
            "metrics": asdict(self.metrics),
            "events": self.events,
            "trades": [asdict(t) for t in self.trades],
            "equity_curve": [asdict(p) for p in self.equity_curve],
        }


class BacktestEngine:
    def __init__(
        self, config: StrategyConfig, vol_model: VolSurfaceModel | None = None, initial_capital: float = 100_000.0
    ):
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        self.cfg = config
        self.vol = vol_model or VolSurfaceModel()
        self.initial_capital = initial_capital

    # ---------- helpers ----------
    def _t(self, today: date, expiry: date) -> float:
        return max((expiry - today).days, 0) / 365.0

    def _round_strike(self, k: float) -> float:
        step = self.cfg.strike_step
        return max(step, round(k / step) * step)

    def _mark(self, opt: OpenOption, today: date, spot: float, atm: float) -> float:
        t = self._t(today, opt.expiry)
        iv = self.vol.iv(atm, spot, opt.strike)
        return pricing.price(opt.kind, spot, opt.strike, t, self.cfg.risk_free_rate, iv)

    def _pick_strike(self, kind: OptionType, delta: float, spot: float, t: float, atm: float) -> tuple[float, float]:
        signed = -delta if kind is OptionType.PUT else delta
        iv = atm
        strike = spot
        for _ in range(3):  # fixed-point: strike depends on skewed IV, which depends on strike
            strike = pricing.strike_for_delta(kind, signed, spot, t, self.cfg.risk_free_rate, iv)
            iv = self.vol.iv(atm, spot, strike)
        return self._round_strike(strike), iv

    # ---------- main loop ----------
    def run(self, series: PriceSeries) -> BacktestResult:
        cfg = self.cfg
        mult = cfg.contract_multiplier
        atm_series = self.vol.atm_series(series)
        cash = self.initial_capital
        shares = 0
        opt: OpenOption | None = None
        trades: list[Trade] = []
        curve: list[EquityPoint] = []
        events = {
            "entries": 0,
            "assignments": 0,
            "called_away": 0,
            "profit_takes": 0,
            "stops": 0,
            "rolls": 0,
            "expired_worthless": 0,
            "skipped_iv_filter": 0,
            "skipped_capital": 0,
        }
        last = len(series) - 1
        bench_units = self.initial_capital / series.closes[0]

        def close(o: OpenOption, today: date, spot: float, px: float, reason: str) -> None:
            nonlocal cash
            cash -= px * mult * o.contracts + cfg.commission_per_contract * o.contracts
            trades.append(self._trade(o, today, spot, px, reason))

        for i, (today, spot) in enumerate(zip(series.dates, series.closes, strict=True)):
            atm = atm_series[i]

            # 1) manage open option
            if opt is not None:
                if today >= opt.expiry:
                    intrinsic = pricing.intrinsic(opt.kind, spot, opt.strike)
                    if intrinsic <= 0:
                        events["expired_worthless"] += 1
                        trades.append(self._trade(opt, today, spot, 0.0, "expired"))
                    elif opt.kind is OptionType.PUT and cfg.kind is StrategyKind.WHEEL:
                        events["assignments"] += 1
                        cash -= opt.strike * mult * opt.contracts
                        shares += mult * opt.contracts
                        # option P&L is booked at intrinsic; the shares now carry the mark-to-market
                        trades.append(self._trade(opt, today, spot, intrinsic, "assigned"))
                    elif opt.kind is OptionType.PUT:
                        events["assignments"] += 1
                        cash -= intrinsic * mult * opt.contracts  # cash-settled
                        trades.append(self._trade(opt, today, spot, intrinsic, "assigned"))
                    else:  # covered call in the money -> shares called away
                        events["called_away"] += 1
                        cash += opt.strike * mult * opt.contracts
                        shares -= mult * opt.contracts
                        trades.append(self._trade(opt, today, spot, intrinsic, "called_away"))
                    opt = None
                else:
                    mid = self._mark(opt, today, spot, atm)
                    opt.last_mark = mid
                    buy_px = mid * (1 + cfg.slippage)
                    days_left = (opt.expiry - today).days
                    reason = None
                    if cfg.profit_take is not None and buy_px <= opt.entry_price * (1 - cfg.profit_take):
                        reason, key = "profit_take", "profit_takes"
                    elif cfg.stop_loss_multiple is not None and mid >= opt.entry_price * cfg.stop_loss_multiple:
                        reason, key = "stop_loss", "stops"
                    elif cfg.roll_dte and days_left <= cfg.roll_dte:
                        reason, key = "roll", "rolls"
                    elif i == last:
                        reason, key = "end_of_data", ""
                    if reason:
                        close(opt, today, spot, buy_px, reason)
                        if key:
                            events[key] += 1
                        opt = None

            # 2) look for a new entry (never on the final bar)
            if opt is None and i < last:
                expiry = today + timedelta(days=cfg.dte)
                t = self._t(today, expiry)
                if shares > 0 and cfg.kind is StrategyKind.WHEEL:
                    strike, iv = self._pick_strike(OptionType.CALL, cfg.call_delta, spot, t, atm)
                    contracts = shares // mult
                    kind = OptionType.CALL
                else:
                    kind = OptionType.PUT
                    if (cfg.min_entry_iv is not None and atm < cfg.min_entry_iv) or (
                        cfg.max_entry_iv is not None and atm > cfg.max_entry_iv
                    ):
                        events["skipped_iv_filter"] += 1
                        contracts = 0
                        strike, iv = 0.0, atm
                    else:
                        strike, iv = self._pick_strike(OptionType.PUT, cfg.put_delta, spot, t, atm)
                        equity_now = cash + shares * spot
                        contracts = math.floor(equity_now * cfg.allocation / (strike * mult))
                        if contracts <= 0:
                            events["skipped_capital"] += 1
                if contracts > 0:
                    iv = self.vol.iv(atm, spot, strike)
                    mid = pricing.price(kind, spot, strike, t, cfg.risk_free_rate, iv)
                    credit = mid * (1 - cfg.slippage)
                    if credit * mult >= cfg.commission_per_contract:  # don't sell for less than fees
                        cash += credit * mult * contracts - cfg.commission_per_contract * contracts
                        opt = OpenOption(kind, strike, expiry, contracts, today, credit, spot, iv, mid)
                        events["entries"] += 1

            # 3) mark-to-market
            opt_liab = 0.0
            delta_dollars = shares * spot
            if opt is not None:
                t = self._t(today, opt.expiry)
                iv = self.vol.iv(atm, spot, opt.strike)
                g = pricing.greeks(opt.kind, spot, opt.strike, t, cfg.risk_free_rate, iv)
                opt.last_mark = g.price
                opt_liab = g.price * mult * opt.contracts
                delta_dollars += -g.delta * mult * opt.contracts * spot
            curve.append(
                EquityPoint(
                    date=today.isoformat(),
                    equity=round(cash + shares * spot - opt_liab, 2),
                    benchmark=round(bench_units * spot, 2),
                    spot=spot,
                    atm_iv=round(atm, 4),
                    delta_dollars=round(delta_dollars, 2),
                )
            )

        metrics = compute_metrics(
            [p.equity for p in curve], [p.benchmark for p in curve], [t.pnl for t in trades], cfg.risk_free_rate
        )
        return BacktestResult(series.symbol, cfg.model_dump(mode="json"), curve, trades, metrics, events)

    def _trade(self, o: OpenOption, today: date, spot: float, exit_px: float, reason: str) -> Trade:
        mult = self.cfg.contract_multiplier
        pnl = (o.entry_price - exit_px) * mult * o.contracts - 2 * self.cfg.commission_per_contract * o.contracts
        if reason in ("expired", "assigned", "called_away"):
            pnl += self.cfg.commission_per_contract * o.contracts  # no closing commission on expiry
        return Trade(
            kind=o.kind.value,
            strike=o.strike,
            contracts=o.contracts,
            entry_date=o.entry_date.isoformat(),
            exit_date=today.isoformat(),
            entry_price=round(o.entry_price, 4),
            exit_price=round(exit_px, 4),
            entry_spot=round(o.entry_spot, 4),
            exit_spot=round(spot, 4),
            entry_iv=round(o.entry_iv, 4),
            pnl=round(pnl, 2),
            exit_reason=reason,
            days_held=(today - o.entry_date).days,
        )


def run_backtest(
    series: PriceSeries,
    config: StrategyConfig,
    *,
    initial_capital: float = 100_000.0,
    vol_model: VolSurfaceModel | None = None,
) -> BacktestResult:
    return BacktestEngine(config, vol_model, initial_capital).run(series)
