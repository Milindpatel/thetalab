import math

import pytest

from thetalab import pricing
from thetalab.pricing import OptionType

CALL, PUT = OptionType.CALL, OptionType.PUT


def test_textbook_value():
    # Hull: S=K=100, T=1, r=5%, sigma=20% -> call 10.4506, put 5.5735
    assert pricing.price(CALL, 100, 100, 1, 0.05, 0.2) == pytest.approx(10.4506, abs=1e-4)
    assert pricing.price(PUT, 100, 100, 1, 0.05, 0.2) == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("k", [60, 90, 100, 115, 160])
@pytest.mark.parametrize("q", [0.0, 0.02])
def test_put_call_parity(k, q):
    s, t, r, v = 100, 0.75, 0.03, 0.35
    c = pricing.price(CALL, s, k, t, r, v, q)
    p = pricing.price(PUT, s, k, t, r, v, q)
    assert c - p == pytest.approx(s * math.exp(-q * t) - k * math.exp(-r * t), abs=1e-9)


@pytest.mark.parametrize("kind", [CALL, PUT])
def test_greeks_match_finite_differences(kind):
    s, k, t, r, v, h = 50.0, 47.0, 0.3, 0.04, 0.55, 1e-3
    g = pricing.greeks(kind, s, k, t, r, v)

    def f(**kw):
        return pricing.price(kind, kw.get("s", s), k, kw.get("t", t), kw.get("r", r), kw.get("v", v))

    assert g.delta == pytest.approx((f(s=s + h) - f(s=s - h)) / (2 * h), rel=1e-5)
    assert g.gamma == pytest.approx((f(s=s + h) - 2 * f() + f(s=s - h)) / h**2, rel=1e-3)
    assert g.vega == pytest.approx((f(v=v + h) - f(v=v - h)) / (2 * h) / 100, rel=1e-5)
    assert g.rho == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h) / 100, rel=1e-5)
    dt = 1 / 365
    assert g.theta == pytest.approx(f(t=t - dt) - f(), rel=1e-2)


@pytest.mark.parametrize("kind", [CALL, PUT])
@pytest.mark.parametrize("k", [40, 80, 100, 125, 200])
@pytest.mark.parametrize("vol", [0.08, 0.3, 1.2])
def test_implied_vol_roundtrip(kind, k, vol):
    px = pricing.price(kind, 100, k, 0.5, 0.04, vol)
    lower = pricing.price(kind, 100, k, 0.5, 0.04, 0.0)
    if px - lower < 1e-4:
        pytest.skip("no time value left: implied vol is not identifiable")
    assert pricing.implied_vol(kind, px, 100, k, 0.5, 0.04) == pytest.approx(vol, abs=1e-5)


def test_implied_vol_rejects_arbitrage_violations():
    with pytest.raises(ValueError, match="no-arbitrage"):
        pricing.implied_vol(CALL, 0.01, 100, 50, 1, 0.0)  # below intrinsic
    with pytest.raises(ValueError):
        pricing.implied_vol(CALL, 101, 100, 100, 1, 0.0)  # above spot


@pytest.mark.parametrize("target", [-0.05, -0.16, -0.3, -0.5])
def test_strike_for_put_delta_roundtrip(target):
    k = pricing.strike_for_delta(PUT, target, 80, 30 / 365, 0.04, 0.6)
    assert pricing.greeks(PUT, 80, k, 30 / 365, 0.04, 0.6).delta == pytest.approx(target, abs=1e-9)


def test_strike_for_call_delta_roundtrip():
    k = pricing.strike_for_delta(CALL, 0.25, 80, 45 / 365, 0.04, 0.4, 0.01)
    assert pricing.greeks(CALL, 80, k, 45 / 365, 0.04, 0.4, 0.01).delta == pytest.approx(0.25, abs=1e-9)


def test_expiry_and_zero_vol_edge_cases():
    assert pricing.price(PUT, 90, 100, 0, 0.05, 0.3) == pytest.approx(10)
    assert pricing.greeks(PUT, 90, 100, 0, 0.05, 0.3).delta == -1
    assert pricing.greeks(CALL, 90, 100, 0, 0.05, 0.3).delta == 0
    assert pricing.price(CALL, 100, 90, 1, 0.0, 0.0) == pytest.approx(10)


@pytest.mark.parametrize(
    "args", [(-1, 100, 1, 0.0, 0.2), (100, 0, 1, 0.0, 0.2), (100, 100, -1, 0.0, 0.2), (100, 100, 1, 0.0, -0.1)]
)
def test_input_validation(args):
    with pytest.raises(ValueError):
        pricing.price(CALL, *args)


def test_inverse_normal_cdf():
    for p in (1e-6, 0.01, 0.2, 0.5, 0.8, 0.99, 1 - 1e-6):
        assert pricing.norm_cdf(pricing._inv_norm_cdf(p)) == pytest.approx(p, rel=1e-9)
