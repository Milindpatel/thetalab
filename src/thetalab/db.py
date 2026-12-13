"""Persistence for backtest runs (SQLAlchemy 2.x; PostgreSQL in prod, SQLite for dev/tests)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Integer, String, Text, create_engine, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class BacktestRun(Base):
    __tablename__ = "backtest_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    status: Mapped[str] = mapped_column(String(16), index=True, default="queued")
    label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    request: Mapped[dict[str, Any]] = mapped_column(JSON)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    metrics: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Repository:
    def __init__(self, url: str):
        kwargs: dict[str, Any] = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        self.engine: Engine = create_engine(url, **kwargs)
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    def create_schema(self) -> None:
        Base.metadata.create_all(self.engine)

    def session(self) -> Session:
        return self._sessions()

    def create_run(self, request: dict[str, Any], label: str | None) -> BacktestRun:
        with self.session() as s, s.begin():
            run = BacktestRun(request=request, label=label, status="queued")
            s.add(run)
        return run

    def get(self, run_id: str) -> BacktestRun | None:
        with self.session() as s:
            return s.get(BacktestRun, run_id)

    def list_recent(self, limit: int = 20, status: str | None = None) -> list[BacktestRun]:
        with self.session() as s:
            q = select(BacktestRun).order_by(BacktestRun.created_at.desc()).limit(limit)
            if status:
                q = q.where(BacktestRun.status == status)
            return list(s.scalars(q))

    def claim(self, run_id: str) -> BacktestRun | None:
        """Atomically move a run from queued (or a crashed 'running') into running.

        The conditional UPDATE makes redelivered queue messages idempotent: a run
        that already succeeded/failed is never executed twice.
        """
        with self.session() as s, s.begin():
            res = s.execute(
                update(BacktestRun)
                .where(BacktestRun.id == run_id, BacktestRun.status.in_(("queued", "running")))
                .values(status="running", started_at=utcnow(), attempts=BacktestRun.attempts + 1)
            )
            if getattr(res, "rowcount", 0) != 1:
                return None
            return s.get(BacktestRun, run_id)

    def complete(self, run_id: str, result: dict[str, Any], metrics: dict[str, Any]) -> None:
        with self.session() as s, s.begin():
            s.execute(
                update(BacktestRun)
                .where(BacktestRun.id == run_id)
                .values(status="succeeded", result=result, metrics=metrics, error=None, finished_at=utcnow())
            )

    def fail(self, run_id: str, error: str, *, retry: bool) -> None:
        with self.session() as s, s.begin():
            s.execute(
                update(BacktestRun)
                .where(BacktestRun.id == run_id)
                .values(
                    status="queued" if retry else "failed", error=error[:4000], finished_at=None if retry else utcnow()
                )
            )
