"""Command-line interface.

thetalab backtest --leverage 3 --put-delta 0.16 --dte 30
thetalab backtest --config examples/wheel-3x.json --json out.json
thetalab price put --spot 50 --strike 45 --dte 30 --iv 0.6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from . import pricing
from .backtest import run_backtest
from .pricing import OptionType
from .schemas import BacktestRequest, DataSpec
from .strategy import StrategyConfig


def _pct(x: float) -> str:
    return f"{x * 100:6.2f}%"


def cmd_backtest(args: argparse.Namespace) -> int:
    if args.config:
        req = BacktestRequest.model_validate_json(Path(args.config).read_text())
    else:
        data: dict[str, object] = {"days": args.days, "seed": args.seed, "leverage": args.leverage}
        if args.csv:
            data |= {"source": "csv", "csv": Path(args.csv).read_text(), "symbol": Path(args.csv).stem[:16]}
        req = BacktestRequest(
            data=DataSpec.model_validate(data),
            strategy=StrategyConfig.model_validate(
                {
                    "kind": args.kind,
                    "put_delta": args.put_delta,
                    "dte": args.dte,
                    "profit_take": args.profit_take,
                    "stop_loss_multiple": args.stop,
                }
            ),
            initial_capital=args.capital,
        )
    series = req.data.build()
    res = run_backtest(series, req.strategy, initial_capital=req.initial_capital)
    m = res.metrics
    print(f"{res.symbol}: {len(series)} bars, {series.dates[0]} -> {series.dates[-1]}  strategy={req.strategy.kind}")
    rows = [
        ("Total return", _pct(m.total_return), "Buy & hold", _pct(m.benchmark_return)),
        ("CAGR", _pct(m.cagr), "Ann. vol", _pct(m.annual_vol)),
        ("Sharpe", f"{m.sharpe:7.2f}", "Sortino", f"{m.sortino:7.2f}"),
        ("Max drawdown", _pct(m.max_drawdown), "B&H drawdown", _pct(m.benchmark_max_drawdown)),
        ("Trades", f"{m.num_trades:7d}", "Win rate", _pct(m.win_rate)),
        ("Profit factor", f"{m.profit_factor:7.2f}", "1d CVaR 95", _pct(m.cvar_95)),
    ]
    for a, b, c, d in rows:
        print(f"  {a:<14}{b:>9}    {c:<14}{d:>9}")
    print("  events:", ", ".join(f"{k}={v}" for k, v in res.events.items() if v))
    if args.json:
        Path(args.json).write_text(json.dumps(res.to_dict(), indent=2))
        print(f"  full result written to {args.json}")
    return 0


def cmd_price(args: argparse.Namespace) -> int:
    g = pricing.greeks(OptionType(args.kind), args.spot, args.strike, args.dte / 365, args.rate, args.iv)
    for k in ("price", "delta", "gamma", "theta", "vega", "rho"):
        print(f"{k:>6}: {getattr(g, k): .5f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="thetalab", description="Options strategy backtesting and risk analytics")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("backtest", help="run a backtest and print a performance report")
    b.add_argument("--config", help="JSON file matching the POST /v1/backtests body")
    b.add_argument("--csv", help="CSV with date,close columns (default: synthetic regime-switching path)")
    b.add_argument("--kind", choices=["short_put", "wheel"], default="short_put")
    b.add_argument("--days", type=int, default=756)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--leverage", type=float, default=1.0)
    b.add_argument("--put-delta", type=float, default=0.20)
    b.add_argument("--dte", type=int, default=30)
    b.add_argument("--profit-take", type=float, default=0.5)
    b.add_argument("--stop", type=float, default=2.5)
    b.add_argument("--capital", type=float, default=100_000)
    b.add_argument("--json", help="write the full result (trades, equity curve) to this file")
    b.set_defaults(func=cmd_backtest)

    pr = sub.add_parser("price", help="price an option and show its Greeks")
    pr.add_argument("kind", choices=["call", "put"])
    pr.add_argument("--spot", type=float, required=True)
    pr.add_argument("--strike", type=float, required=True)
    pr.add_argument("--dte", type=int, required=True)
    pr.add_argument("--iv", type=float, required=True)
    pr.add_argument("--rate", type=float, default=0.04)
    pr.set_defaults(func=cmd_price)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValidationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
