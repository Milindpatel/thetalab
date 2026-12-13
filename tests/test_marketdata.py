from datetime import date

import numpy as np
import pytest

from thetalab.marketdata import (
    PriceSeries,
    VolSurfaceModel,
    business_days,
    generate_underlying,
    leveraged,
    load_csv,
    realized_vol,
)


def test_generation_is_deterministic_and_well_formed():
    a = generate_underlying(seed=3, days=300)
    b = generate_underlying(seed=3, days=300)
    c = generate_underlying(seed=4, days=300)
    assert a.closes == b.closes and a.closes != c.closes
    assert len(a) == 300 and all(d.weekday() < 5 for d in a.dates)
    assert 0 <= a.meta["stressed_fraction"] <= 1


def test_stress_regime_raises_realised_vol():
    from thetalab.marketdata import RegimeParams

    calm = generate_underlying(seed=1, days=1000, regime=RegimeParams(p_calm_to_stress=0.0))
    wild = generate_underlying(seed=1, days=1000, regime=RegimeParams(p_calm_to_stress=0.2, p_stress_to_calm=0.05))
    assert realized_vol(wild) > realized_vol(calm) * 1.5
    assert realized_vol(calm) == pytest.approx(0.16, abs=0.02)


def test_leveraged_etf_volatility_decay():
    # underlying goes +10% then back to start every two days -> flat; a 3x fund must bleed
    closes = [100.0]
    for i in range(100):
        closes.append(closes[-1] * (1.1 if i % 2 == 0 else 1 / 1.1))
    base = PriceSeries("X", business_days(date(2024, 1, 1), 101), closes)
    lev = leveraged(base, 3, expense_ratio=0.0)
    assert base.closes[-1] == pytest.approx(100)
    assert lev.closes[-1] < 60
    first_day = lev.closes[1] / lev.closes[0] - 1
    assert first_day == pytest.approx(0.30)


def test_inverse_leverage_and_validation():
    s = generate_underlying(days=50)
    inv = leveraged(s, -1, expense_ratio=0)
    r_u, r_i = np.diff(s.closes) / s.closes[:-1], np.diff(inv.closes) / inv.closes[:-1]
    assert np.allclose(r_i, -r_u, atol=1e-6)
    with pytest.raises(ValueError):
        leveraged(s, 0)


def test_load_csv_prefers_adj_close_and_sorts():
    text = "Date,Close,Adj_Close\n2024-01-03,11,10.5\n2024-01-02,10,9.5\n"
    s = load_csv(text, "ABC")
    assert s.dates == [date(2024, 1, 2), date(2024, 1, 3)] and s.closes == [9.5, 10.5]


@pytest.mark.parametrize(
    "text,msg",
    [
        ("", "empty"),
        ("day,close\n2024-01-01,1\n2024-01-02,2", "date"),
        ("date,open\n2024-01-01,1\n2024-01-02,2", "close"),
        ("date,close\n2024-01-01,abc\n2024-01-02,2", "row 2"),
        ("date,close\n2024-01-01,1\n2024-01-01,2", "increasing"),
        ("date,close\n2024-01-01,-1\n2024-01-02,2", "positive"),
    ],
)
def test_load_csv_errors(text, msg):
    with pytest.raises(ValueError, match=msg):
        load_csv(text)


def test_vol_surface_skew_and_bounds():
    m = VolSurfaceModel()
    assert m.iv(0.3, 100, 80) > m.iv(0.3, 100, 100) > m.iv(0.3, 100, 120)
    assert m.iv(0.01, 100, 100) == m.floor
    atm = m.atm_series(generate_underlying(days=200))
    assert len(atm) == 200 and all(m.floor <= v <= m.cap for v in atm)
