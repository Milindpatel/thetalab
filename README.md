# thetalab

[![CI](https://github.com/Milindpatel/thetalab/actions/workflows/ci.yml/badge.svg)](https://github.com/Milindpatel/thetalab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**thetalab** is an options-strategy backtesting and risk-analytics service built for premium sellers. It answers questions like *"how does a 16-delta, 30-DTE cash-secured put on a 3x leveraged ETF behave through a crash, with a 50% profit-take and a 2.5x stop?"* It has a self-written Black-Scholes pricing and Greeks engine, a deterministic event-driven backtester (short puts and the wheel), a regime-switching market model that reproduces leveraged-ETF volatility decay, and portfolio stress testing. All of it is exposed through a FastAPI service where Redis Streams workers run backtests on PostgreSQL, plus a CLI and a live dashboard. It runs fully offline with no market-data vendor or API key.

> The dashboard (`/`) shows equity vs buy-and-hold, the underlying with its model ATM implied vol, a delta × DTE Sharpe heatmap and the full trade blotter. In the default demo (3x leveraged path, seed 7), the leveraged ETF suffers a 95% drawdown while a 16-delta short-put program limits its drawdown to 33%.

## Features

- **Pricing engine (no SciPy):** Black-Scholes-Merton price, delta, gamma, theta, vega and rho, with dividend yield. Implied vol uses a Newton-Raphson solver with a bisection fallback and no-arbitrage bounds checking. A closed-form *strike-for-target-delta* solver uses an inverse-normal approximation accurate to 1e-12.
- **Market model:** a two-state Markov regime-switching GBM (calm/stressed) that produces vol clustering and crashes. It derives daily-rebalanced **leveraged and inverse ETFs**, which reproduces volatility decay and expense drag, and it can also load your own `date,close` CSV.
- **Volatility surface:** ATM IV is EWMA realised vol times a variance-risk-premium multiplier, with put skew that makes OTM puts richer than calls.
- **Backtester:** a day-by-day, deterministic engine for **cash-secured short puts** and **the wheel** (puts → assignment → covered calls → called away). It supports:
  - delta-targeted strikes with a skew-aware fixed-point
  - profit-take, stop-loss as a multiple of credit, and a roll window
  - IV entry filters to avoid crash regimes
  - slippage and commissions on every fill
  - capital-aware position sizing
- **Metrics:** CAGR, Sharpe, Sortino, Calmar, max drawdown and its duration, 1-day historical VaR/CVaR 95, win rate, profit factor and expectancy, all compared against buy-and-hold.
- **Risk:** portfolio Greeks for any mix of option and stock legs, plus a **full-revaluation spot × vol scenario grid** with time decay (`days_forward`).
- **Parameter sweeps:** a delta × DTE grid search that reports the best cell by Sharpe.
- **Distributed execution:** the API enqueues a backtest and returns `202 Accepted`. Workers consume through a **Redis Streams consumer group** with at-least-once delivery, `XAUTOCLAIM` recovery of work from crashed workers, and idempotent DB claims. Transient errors are retried and bad input is failed immediately.
- **Dashboard** at `/`: run backtests, sweep parameters and browse past runs. It uses a locally vendored Chart.js (`bash scripts/vendor_assets.sh`) and falls back to a pinned, SRI-checked CDN build.
- **CLI:** `thetalab backtest …` and `thetalab price …`.

## Architecture

```mermaid
flowchart LR
    subgraph Clients
      UI[Dashboard /]
      CLI[thetalab CLI]
      HTTP[REST clients]
    end

    subgraph API["FastAPI (uvicorn)"]
      R1["/v1/pricing/*<br/>/v1/risk/*<br/>/v1/sweeps"]
      R2["/v1/backtests"]
    end

    subgraph Core["thetalab core (pure Python)"]
      P[pricing<br/>BSM · Greeks · IV]
      MD[marketdata<br/>regime GBM · leverage · CSV · vol surface]
      BT[backtest engine]
      M[metrics]
      RK[risk<br/>book Greeks · scenarios]
    end

    Q[(Redis Stream<br/>consumer group)]
    DB[(PostgreSQL<br/>backtest_runs)]
    W1[worker 1]
    W2[worker N]

    UI & HTTP --> API
    CLI --> Core
    R1 --> Core
    R2 -- "insert run (queued)" --> DB
    R2 -- XADD run_id --> Q
    Q -- XREADGROUP --> W1 & W2
    W1 & W2 -- "conditional claim → run → result" --> DB
    W1 & W2 --> Core
    W1 & W2 -- "XACK / XAUTOCLAIM" --> Q
    BT --> P & MD & M
    RK --> P
```

**Request lifecycle for a backtest:**

1. `POST /v1/backtests` validates the request. The data spec is built eagerly, so a malformed CSV fails with a 422 before anything is queued.
2. The API inserts a `queued` row and publishes the run id to the stream.
3. A worker reads the id through `XREADGROUP` and runs an atomic `UPDATE … WHERE status IN ('queued','running')`. If that update doesn't affect exactly one row, the message is a duplicate and is acked without being executed.
4. The worker runs the engine, stores the full result (equity curve and trades) as JSON plus a metrics summary, and then `XACK`s the message.
5. If a worker dies mid-run, the message stays in the Pending Entries List. Another worker reclaims it with `XAUTOCLAIM` after `THETALAB_RECLAIM_IDLE_MS`.

For single-process development (`THETALAB_QUEUE_BACKEND=memory`, the default), the same `Worker` drains an in-memory queue in a FastAPI background task, so the code path is identical to production.

### Module map

| Module | Responsibility |
|---|---|
| `pricing.py` | BSM pricing, Greeks, implied vol, strike-for-delta, inverse normal CDF |
| `marketdata.py` | `PriceSeries`, regime-switching generator, leveraged ETFs, CSV loader, `VolSurfaceModel` |
| `strategy.py` | `StrategyConfig` (Pydantic): one schema shared by the engine, API and CLI |
| `backtest.py` | Event-driven engine: entries, exits, assignment, covered calls, mark-to-market |
| `metrics.py` | Performance and tail-risk statistics |
| `risk.py` | Book Greeks and spot × vol scenario revaluation |
| `jobqueue.py` | `JobQueue` protocol with `MemoryQueue` and `RedisStreamQueue` implementations |
| `db.py` | SQLAlchemy 2.x model and repository with idempotent claim, complete and fail |
| `worker.py` | Consumer loop with retry policy, stale reclaim and graceful SIGTERM |
| `api.py` | FastAPI app factory, routes and dashboard |
| `cli.py` | `thetalab` command |

## Tech stack

Python 3.12+, FastAPI, Pydantic v2, SQLAlchemy 2.x, PostgreSQL 16 (SQLite for dev and tests), Redis 7 Streams, NumPy, Chart.js, pytest, Ruff, mypy (strict), Docker Compose and GitHub Actions.

## Quick start

### Local (no services required)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
bash scripts/vendor_assets.sh  # optional: vendor Chart.js for offline dashboard use (needs npm)

# CLI
thetalab backtest --leverage 3 --seed 11 --put-delta 0.16 --dte 30
thetalab backtest --config examples/wheel-3x.json --json result.json
thetalab backtest --csv examples/prices.csv --kind wheel
thetalab price put --spot 50 --strike 45 --dte 30 --iv 0.6

# API + dashboard (SQLite, in-process queue)
uvicorn --factory thetalab.api:app_factory --reload
open http://localhost:8000        # interactive API docs at /docs
```

Sample CLI output:

```
SYNx3: 756 bars, 2022-01-03 -> 2024-11-25  strategy=short_put
  Total return     33.59%    Buy & hold      102.90%
  CAGR             10.13%    Ann. vol         14.58%
  Sharpe             0.46    Sortino            0.30
  Max drawdown     21.38%    B&H drawdown     70.48%
  Trades              125    Win rate         80.80%
  Profit factor      1.30    1d CVaR 95        2.92%
  events: entries=125, profit_takes=100, stops=24
```

### Full stack with Docker Compose (API, 2 workers, PostgreSQL, Redis)

```bash
docker compose up --build
open http://localhost:8000
```

### API examples

```bash
# queue a backtest
curl -s -XPOST localhost:8000/v1/backtests -H 'content-type: application/json' \
  -d '{"data":{"leverage":3,"seed":11},"strategy":{"put_delta":0.16,"dte":30,"max_entry_iv":1.2}}'
# poll it (add ?full=true for the equity curve and trades)
curl -s localhost:8000/v1/backtests/<id>

# stress a short-put book: spot -20..+20%, IV +0/+20 points
curl -s -XPOST localhost:8000/v1/risk/scenarios -H 'content-type: application/json' -d '{
  "book": {"spot": 50, "legs": [{"instrument":"put","quantity":-5,"strike":45,"dte":30,"iv":0.6}]},
  "spot_shocks": [-0.2,-0.1,0,0.1,0.2], "vol_shocks": [0,0.2]}'
```

| Endpoint | Description |
|---|---|
| `POST /v1/pricing/option` | Price and Greeks |
| `POST /v1/pricing/implied-vol` | Implied vol from a market price |
| `POST /v1/risk/greeks` | Aggregate Greeks for a book of legs |
| `POST /v1/risk/scenarios` | Spot × vol P&L grid with optional time decay |
| `POST /v1/sweeps` | Synchronous delta × DTE grid (≤ 36 cells) |
| `POST /v1/backtests` | Queue a backtest (`202`) |
| `GET /v1/backtests[/{id}]` | List runs, or get one with `?full=true` |
| `GET /health` | Liveness, queue backend and depth |

## Testing

```bash
pytest                       # unit + API tests (integration tests skip without services)
ruff check . && ruff format --check . && mypy

# integration tests against real Redis + PostgreSQL
export THETALAB_TEST_REDIS_URL=redis://localhost:6379/0
export THETALAB_TEST_DATABASE_URL=postgresql+psycopg://thetalab:thetalab@localhost:5432/thetalab_test
pytest -m integration
```

The suite has 110+ tests. Some highlights:

- **Pricing correctness:** textbook values (Hull), put-call parity with dividends, every Greek checked against finite differences, and IV and strike-for-delta round trips across moneyness and vol levels.
- **Accounting invariant:** for cash-settled short puts, final equity must equal starting capital plus the sum of realised trade P&L, checked across seeds and configs.
- **Engine behaviour:** exit-rule thresholds, the wheel's assign → covered-call → called-away cycle, IV filters, cost sensitivity and capital limits.
- **Market model:** leveraged-ETF decay (a flat underlying makes a 3x fund bleed), inverse tracking, and CSV error handling.
- **Queue semantics:** duplicate delivery is idempotent, transient failures retry up to `max_attempts`, invalid payloads are never retried, and stale messages are reclaimed.
- **Integration:** a Redis consumer group with no double delivery, `XAUTOCLAIM` from a dead consumer, and end-to-end Postgres + Redis + worker.

CI runs lint, strict mypy, the full suite against Postgres and Redis service containers, a wheel build and a Docker image build.

## Design decisions and trade-offs

- **The engine is a pure function.** `(series, config, vol_model) → result` has no I/O, which makes it deterministic, trivially testable, and safe to run in any worker, the CLI or a sweep. Persistence and queuing wrap it rather than living inside it.
- **Prices come from a model surface, not historical quotes.** Historical option chains are expensive and licensed. A realised-vol × VRP surface with skew captures the first-order economics of premium selling (rich puts, IV spikes in selloffs) and keeps the project runnable offline. The trade-off is that the absolute P&L is model-dependent, so treat results as *relative* comparisons between rules. The roadmap covers plugging in real chains.
- **At-least-once delivery plus idempotent claims, not exactly-once.** Redis Streams can redeliver. Rather than distributed locks, the worker makes the DB transition conditional, so redelivery is harmless and crash recovery is a plain `XAUTOCLAIM`.
- **Error classification.** `ValidationError` and `ValueError` mean bad input, which fails immediately. Anything else is treated as transient and requeued until `max_attempts`, so poison messages can't loop forever.
- **Cash-settled vs physical assignment.** `short_put` cash-settles, which keeps the accounting invariant exact and testable. `wheel` takes physical delivery and models the stock leg.
- **Sweeps are synchronous and bounded (≤ 36 cells).** That's fast enough on the model surface. Larger grids should become queued jobs (see roadmap).
- **The memory queue mirrors production.** The same `Worker` class runs in-process for dev and tests, so there's no separate "test mode" code path.

## Roadmap

- [ ] Multi-leg strategies: put credit spreads and iron condors with defined-risk margin
- [ ] Real option-chain ingestion (CBOE / ORATS CSV) to replace the model surface
- [ ] Walk-forward optimisation and out-of-sample reporting for sweeps
- [ ] Monte Carlo confidence bands across seeds
- [ ] Queued, cancellable sweeps with progress events over SSE
- [ ] Prometheus metrics for queue depth, run latency and failure rate

See the [open "Feature idea" issues](https://github.com/Milindpatel/thetalab/issues) for detailed acceptance criteria.

> **Disclaimer:** this is an educational and research tool, not investment advice. Short options on leveraged ETFs can lose substantially more than the premium collected.

## License

[MIT](LICENSE)
