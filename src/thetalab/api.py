"""FastAPI application: pricing, risk, synchronous sweeps and queued backtests."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib import resources
from typing import Annotated, Any

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, pricing
from .backtest import run_backtest
from .db import BacktestRun, Repository
from .jobqueue import JobQueue, MemoryQueue, RedisStreamQueue
from .marketdata import realized_vol
from .pricing import OptionType
from .risk import Book, BookGreeks, ScenarioGrid, book_greeks, scenario_grid
from .schemas import (
    BacktestDetail,
    BacktestRequest,
    BacktestSummary,
    ImpliedVolRequest,
    OptionPriceRequest,
    ScenarioRequest,
    SweepRequest,
)
from .settings import Settings
from .worker import Worker

log = logging.getLogger("thetalab.api")


def _summary(run: BacktestRun) -> dict[str, Any]:
    m = run.metrics or None
    keep = ("total_return", "cagr", "sharpe", "sortino", "max_drawdown", "win_rate", "num_trades", "benchmark_return")
    return {
        "id": run.id,
        "status": run.status,
        "label": run.label,
        "created_at": run.created_at,
        "finished_at": run.finished_at,
        "attempts": run.attempts,
        "error": run.error,
        "metrics": {k: m[k] for k in keep if k in m} if m else None,
    }


def get_repo(request: Request) -> Repository:
    return request.app.state.repo  # type: ignore[no-any-return]


RepoDep = Annotated[Repository, Depends(get_repo)]


def create_app(
    settings: Settings | None = None, *, repo: Repository | None = None, queue: JobQueue | None = None
) -> FastAPI:
    settings = settings or Settings()
    repo = repo or Repository(settings.database_url)
    if queue is None:
        queue = RedisStreamQueue.from_url(settings.redis_url) if settings.queue_backend == "redis" else MemoryQueue()
    inline_worker = (
        Worker(repo, queue, name="api-inline", max_attempts=settings.max_attempts)
        if isinstance(queue, MemoryQueue)
        else None
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        repo.create_schema()
        yield

    app = FastAPI(
        title="thetalab",
        version=__version__,
        lifespan=lifespan,
        description="Options strategy backtesting and risk analytics",
    )
    app.state.repo = repo
    app.mount("/static", StaticFiles(directory=str(resources.files("thetalab") / "static")), name="static")
    app.state.queue = queue
    app.state.inline_worker = inline_worker

    @app.exception_handler(ValueError)
    async def value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "queue_backend": settings.queue_backend,
            "queue_depth": queue.depth(),
        }

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> str:
        return resources.files("thetalab").joinpath("static/index.html").read_text(encoding="utf-8")

    # ---- pricing ----
    @app.post("/v1/pricing/option")
    def price_option(body: OptionPriceRequest) -> dict[str, float]:
        g = pricing.greeks(
            OptionType(body.kind), body.spot, body.strike, body.dte / 365, body.rate, body.iv, body.dividend_yield
        )
        return {
            "price": round(g.price, 6),
            "delta": round(g.delta, 6),
            "gamma": round(g.gamma, 6),
            "theta": round(g.theta, 6),
            "vega": round(g.vega, 6),
            "rho": round(g.rho, 6),
        }

    @app.post("/v1/pricing/implied-vol")
    def implied_vol(body: ImpliedVolRequest) -> dict[str, float]:
        iv = pricing.implied_vol(OptionType(body.kind), body.price, body.spot, body.strike, body.dte / 365, body.rate)
        return {"implied_vol": round(iv, 6)}

    # ---- risk ----
    @app.post("/v1/risk/greeks")
    def risk_greeks(book: Book) -> BookGreeks:
        return book_greeks(book)

    @app.post("/v1/risk/scenarios")
    def risk_scenarios(body: ScenarioRequest) -> ScenarioGrid:
        return scenario_grid(body.book, body.spot_shocks, body.vol_shocks, body.days_forward)

    # ---- sweeps (synchronous, bounded) ----
    @app.post("/v1/sweeps")
    def sweep(body: SweepRequest) -> dict[str, Any]:
        series = body.data.build()
        cells = []
        for d in body.put_deltas:
            for dte in body.dtes:
                cfg = body.base.model_copy(
                    update={"put_delta": d, "dte": dte, "roll_dte": min(body.base.roll_dte, dte - 1)}
                )
                m = run_backtest(series, cfg, initial_capital=body.initial_capital).metrics
                cells.append(
                    {
                        "put_delta": d,
                        "dte": dte,
                        "total_return": m.total_return,
                        "sharpe": m.sharpe,
                        "max_drawdown": m.max_drawdown,
                        "win_rate": m.win_rate,
                        "num_trades": m.num_trades,
                    }
                )
        best = max(cells, key=lambda c: c["sharpe"])
        return {
            "symbol": series.symbol,
            "observations": len(series),
            "realized_vol": round(realized_vol(series), 4),
            "cells": cells,
            "best_by_sharpe": best,
        }

    # ---- queued backtests ----
    @app.post("/v1/backtests", status_code=202)
    def submit(body: BacktestRequest, background: BackgroundTasks, r: RepoDep) -> BacktestSummary:
        body.data.build()  # fail fast on bad data (e.g. malformed CSV) before queueing
        run = r.create_run(body.model_dump(mode="json"), body.label)
        queue.enqueue(run.id)
        if inline_worker is not None:
            background.add_task(inline_worker.drain)
        return BacktestSummary.model_validate(_summary(run))

    @app.get("/v1/backtests")
    def list_runs(
        r: RepoDep,
        limit: int = Query(20, ge=1, le=100),
        status: str | None = Query(None, pattern="^(queued|running|succeeded|failed)$"),
    ) -> list[BacktestSummary]:
        return [BacktestSummary.model_validate(_summary(x)) for x in r.list_recent(limit, status)]

    @app.get("/v1/backtests/{run_id}")
    def get_run(run_id: str, r: RepoDep, full: bool = False) -> BacktestDetail:
        run = r.get(run_id)
        if run is None:
            raise HTTPException(404, "backtest not found")
        detail = _summary(run) | {"request": run.request}
        if full and run.result is not None:
            detail["result"] = run.result
        return BacktestDetail.model_validate(detail)

    return app


def app_factory() -> FastAPI:  # used by `uvicorn --factory thetalab.api:app_factory`
    return create_app()
