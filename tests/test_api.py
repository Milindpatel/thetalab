SMALL = {"data": {"days": 120, "leverage": 3}, "strategy": {"put_delta": 0.2, "dte": 21}}


def test_health_and_dashboard(client):
    assert client.get("/health").json()["status"] == "ok"
    r = client.get("/")
    assert r.status_code == 200 and "thetalab" in r.text


def test_price_option(client):
    r = client.post(
        "/v1/pricing/option", json={"kind": "call", "spot": 100, "strike": 100, "dte": 365, "iv": 0.2, "rate": 0.05}
    )
    assert r.status_code == 200
    body = r.json()
    assert abs(body["price"] - 10.45) < 0.01 and 0.6 < body["delta"] < 0.65


def test_implied_vol_and_bad_price(client):
    r = client.post("/v1/pricing/implied-vol", json={"kind": "put", "price": 2.5, "spot": 50, "strike": 48, "dte": 30})
    assert r.status_code == 200 and 0.3 < r.json()["implied_vol"] < 1.0
    r = client.post("/v1/pricing/implied-vol", json={"kind": "put", "price": 60, "spot": 50, "strike": 48, "dte": 30})
    assert r.status_code == 422 and "no-arbitrage" in r.json()["detail"]


def test_validation_errors(client):
    assert (
        client.post(
            "/v1/pricing/option", json={"kind": "straddle", "spot": 1, "strike": 1, "dte": 1, "iv": 0.2}
        ).status_code
        == 422
    )
    assert client.post("/v1/backtests", json={"strategy": {"put_delta": 2}}).status_code == 422
    assert client.post("/v1/backtests", json={"data": {"source": "csv"}}).status_code == 422
    bad_csv = {"data": {"source": "csv", "csv": "date,close\nnope,1\n2024-01-02,2"}}
    r = client.post("/v1/backtests", json=bad_csv)
    assert r.status_code == 422 and "bad CSV row" in r.json()["detail"]


def test_backtest_lifecycle(client):
    r = client.post("/v1/backtests", json=SMALL | {"label": "tqqq 20d"})
    assert r.status_code == 202
    run_id = r.json()["id"]
    detail = client.get(f"/v1/backtests/{run_id}").json()  # memory backend executes in a background task
    assert detail["status"] == "succeeded" and detail["attempts"] == 1
    assert "sharpe" in detail["metrics"] and detail.get("result") is None
    full = client.get(f"/v1/backtests/{run_id}?full=true").json()
    assert len(full["result"]["equity_curve"]) == 120 and full["result"]["symbol"] == "SYNx3"
    listed = client.get("/v1/backtests?status=succeeded").json()
    assert [x["id"] for x in listed] == [run_id] and listed[0]["label"] == "tqqq 20d"


def test_backtest_from_csv(client):
    rows = "\n".join(f"2024-{m:02d}-{d:02d},{100 + d * 0.3 - m:.2f}" for m in range(1, 7) for d in range(1, 28))
    r = client.post("/v1/backtests", json={"data": {"source": "csv", "symbol": "MYCSV", "csv": "date,close\n" + rows}})
    d = client.get(f"/v1/backtests/{r.json()['id']}?full=true").json()
    assert d["status"] == "succeeded" and d["result"]["symbol"] == "MYCSV"


def test_missing_run(client):
    assert client.get("/v1/backtests/does-not-exist").status_code == 404


def test_sweep(client):
    r = client.post("/v1/sweeps", json={"data": {"days": 150}, "put_deltas": [0.1, 0.3], "dtes": [14, 30]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["cells"]) == 4 and body["best_by_sharpe"] in body["cells"]
    too_big = {"put_deltas": [0.1] * 8, "dtes": [10] * 8}
    assert client.post("/v1/sweeps", json=too_big).status_code == 422


def test_risk_endpoints(client):
    book = {"spot": 50, "legs": [{"instrument": "put", "quantity": -1, "strike": 45, "dte": 30, "iv": 0.6}]}
    g = client.post("/v1/risk/greeks", json=book).json()
    assert g["delta_shares"] > 0 and g["theta_per_day"] > 0
    s = client.post(
        "/v1/risk/scenarios", json={"book": book, "spot_shocks": [-0.2, 0, 0.2], "vol_shocks": [0, 0.2]}
    ).json()
    assert len(s["pnl"]) == 2 and s["worst"] < 0
    bad = {"spot": 50, "legs": [{"instrument": "put", "quantity": -1}]}
    assert client.post("/v1/risk/greeks", json=bad).status_code == 422


def test_dashboard_prefers_vendored_chartjs_with_pinned_fallback(client):
    html = client.get("/").text
    assert "/static/chart.umd.min.js" in html
    assert "chart.js@4.4.1" in html and "integrity=" in html  # pinned + SRI-checked fallback
    vendored = client.get("/static/chart.umd.min.js")
    if vendored.status_code == 200:  # present after scripts/vendor_assets.sh
        assert "Chart.js" in vendored.text[:200]
    else:
        assert vendored.status_code == 404
