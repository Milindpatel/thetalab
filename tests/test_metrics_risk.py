import pytest

from thetalab.metrics import compute_metrics, max_drawdown
from thetalab.risk import Book, Leg, book_greeks, scenario_grid


def test_max_drawdown():
    mdd, days = max_drawdown([100, 120, 90, 95, 130, 117])
    assert mdd == pytest.approx(0.25) and days == 2


def test_metrics_basic():
    eq = [100, 101, 102, 101, 103, 104]
    m = compute_metrics(eq, eq, [5, -2, 3, -1])
    assert m.total_return == pytest.approx(0.04)
    assert m.win_rate == 0.5 and m.profit_factor == pytest.approx(8 / 3)
    assert m.expectancy == pytest.approx(1.25)
    assert m.benchmark_return == pytest.approx(0.04)
    assert m.sharpe > 0 and m.var_95 >= 0


def test_metrics_flat_and_short():
    m = compute_metrics([100, 100, 100], [100, 100, 100], [])
    assert m.sharpe == 0 and m.max_drawdown == 0 and m.num_trades == 0
    with pytest.raises(ValueError):
        compute_metrics([100], [100], [])


def short_put_book(spot=50.0):
    return Book(spot=spot, legs=[Leg(instrument="put", quantity=-2, strike=45, dte=30, iv=0.6)])


def test_short_put_greeks_signs():
    g = book_greeks(short_put_book())
    assert g.value < 0  # liability
    assert g.delta_shares > 0  # short put is long delta
    assert g.gamma_shares < 0 and g.theta_per_day > 0 and g.vega_per_point < 0


def test_covered_call_reduces_delta():
    stock = Book(spot=50, legs=[Leg(instrument="stock", quantity=100)])
    cc = Book(
        spot=50,
        legs=[Leg(instrument="stock", quantity=100), Leg(instrument="call", quantity=-1, strike=55, dte=30, iv=0.5)],
    )
    assert book_greeks(stock).delta_shares == 100
    assert 0 < book_greeks(cc).delta_shares < 100


def test_scenario_grid_shape_and_center():
    grid = scenario_grid(short_put_book())
    assert len(grid.pnl) == len(grid.vol_shocks) and len(grid.pnl[0]) == len(grid.spot_shocks)
    center = grid.pnl[grid.vol_shocks.index(0.0)][grid.spot_shocks.index(0.0)]
    assert center == 0
    assert grid.worst == grid.pnl[-1][0]  # crash + vol spike is worst for short puts


def test_time_decay_profits_short_put():
    grid = scenario_grid(short_put_book(), [0.0], [0.0], days_forward=10)
    assert grid.pnl[0][0] > 0


def test_leg_validation():
    with pytest.raises(ValueError):
        Leg(instrument="put", quantity=-1)
    with pytest.raises(ValueError):
        Leg(instrument="stock", quantity=0)
