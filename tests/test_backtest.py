import pytest

from thetalab.backtest import run_backtest
from thetalab.marketdata import PriceSeries, business_days, generate_underlying, leveraged
from thetalab.strategy import StrategyConfig, StrategyKind


@pytest.fixture(scope="module")
def tqqq_like():
    return leveraged(generate_underlying(days=756, seed=11), 3)


def test_deterministic(tqqq_like):
    a = run_backtest(tqqq_like, StrategyConfig()).to_dict()
    b = run_backtest(tqqq_like, StrategyConfig()).to_dict()
    assert a == b


@pytest.mark.parametrize("seed", [1, 2, 3, 11])
@pytest.mark.parametrize(
    "cfg",
    [
        StrategyConfig(),
        StrategyConfig(profit_take=None, stop_loss_multiple=None),
        StrategyConfig(put_delta=0.35, dte=14, roll_dte=3),
    ],
)
def test_short_put_accounting_identity(seed, cfg):
    """Cash-settled short puts hold no stock, so final equity must equal
    starting capital plus the sum of realised trade P&L (to rounding)."""
    series = leveraged(generate_underlying(days=504, seed=seed), 2)
    res = run_backtest(series, cfg, initial_capital=50_000)
    realised = sum(t.pnl for t in res.trades)
    assert res.equity_curve[-1].equity == pytest.approx(50_000 + realised, abs=0.01 * len(res.trades) + 0.01)
    assert res.metrics.num_trades == len(res.trades) == res.events["entries"]


def test_exit_rules_are_respected(tqqq_like):
    cfg = StrategyConfig(profit_take=0.5, stop_loss_multiple=2.0, roll_dte=5, dte=30)
    res = run_backtest(tqqq_like, cfg)
    reasons = {t.exit_reason for t in res.trades}
    assert reasons <= {"profit_take", "stop_loss", "roll", "expired", "assigned", "end_of_data"}
    for t in res.trades:
        assert t.days_held <= 30
        if t.exit_reason == "profit_take":
            assert t.exit_price <= t.entry_price * 0.5 + 1e-9
        if t.exit_reason == "stop_loss":
            assert t.exit_price >= t.entry_price * 2.0 * 0.999  # mark >= 2x credit, paid with slippage
        if t.exit_reason == "roll":
            assert t.days_held >= 25


def test_strikes_follow_target_delta(tqqq_like):
    near = run_backtest(tqqq_like, StrategyConfig(put_delta=0.45))
    far = run_backtest(tqqq_like, StrategyConfig(put_delta=0.08))

    def otm(r):
        return sum(t.strike / t.entry_spot for t in r.trades) / len(r.trades)

    assert otm(far) < otm(near) < 1.01


def _crash_then_rally() -> PriceSeries:
    closes = [100 * (0.99**i) for i in range(60)] + [100 * 0.99**59 * (1.012**i) for i in range(1, 200)]
    return PriceSeries("CR", business_days(__import__("datetime").date(2023, 1, 2), len(closes)), closes)


def test_wheel_takes_assignment_and_sells_covered_calls():
    cfg = StrategyConfig(
        kind=StrategyKind.WHEEL, profit_take=None, stop_loss_multiple=None, put_delta=0.3, call_delta=0.3
    )
    res = run_backtest(_crash_then_rally(), cfg)
    kinds = [t.kind for t in res.trades]
    assert res.events["assignments"] >= 1
    assert "call" in kinds
    first_call = kinds.index("call")
    assert res.trades[first_call - 1].exit_reason == "assigned"
    assert res.events["called_away"] >= 1


def test_short_put_never_holds_stock():
    cfg = StrategyConfig(kind=StrategyKind.SHORT_PUT, profit_take=None, stop_loss_multiple=None, put_delta=0.3)
    res = run_backtest(_crash_then_rally(), cfg)
    assert all(t.kind == "put" for t in res.trades)
    assert res.events["assignments"] >= 1


def test_iv_filter_skips_entries(tqqq_like):
    res = run_backtest(tqqq_like, StrategyConfig(max_entry_iv=0.01 + 0.08))
    assert res.events["entries"] == 0 and res.events["skipped_iv_filter"] > 0
    assert res.equity_curve[-1].equity == pytest.approx(100_000)


def test_costs_reduce_performance(tqqq_like):
    free = run_backtest(tqqq_like, StrategyConfig(slippage=0, commission_per_contract=0))
    costly = run_backtest(tqqq_like, StrategyConfig(slippage=0.1, commission_per_contract=5))
    assert costly.metrics.end_equity < free.metrics.end_equity


def test_insufficient_capital_is_reported():
    series = generate_underlying(days=100, start_price=5000)
    res = run_backtest(series, StrategyConfig(), initial_capital=10_000)
    assert res.events["entries"] == 0 and res.events["skipped_capital"] > 0


@pytest.mark.parametrize(
    "bad", [{"roll_dte": 30, "dte": 30}, {"min_entry_iv": 0.5, "max_entry_iv": 0.4}, {"put_delta": 0.9}]
)
def test_config_validation(bad):
    with pytest.raises(ValueError):
        StrategyConfig(**bad)
