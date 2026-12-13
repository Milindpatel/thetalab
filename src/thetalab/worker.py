"""Backtest worker: consumes run ids from the queue and executes them.

Run with ``python -m thetalab.worker`` (one process per core is fine; they
coordinate through the Redis consumer group and the conditional claim in the DB).
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import time
from dataclasses import asdict

from pydantic import ValidationError

from .backtest import run_backtest
from .db import Repository
from .jobqueue import JobQueue, Message, RedisStreamQueue
from .schemas import BacktestRequest
from .settings import Settings

log = logging.getLogger("thetalab.worker")


class Worker:
    def __init__(
        self,
        repo: Repository,
        queue: JobQueue,
        *,
        name: str | None = None,
        max_attempts: int = 3,
        reclaim_idle_ms: int = 60_000,
    ):
        self.repo = repo
        self.queue = queue
        self.name = name or f"{socket.gethostname()}-{os.getpid()}"
        self.max_attempts = max_attempts
        self.reclaim_idle_ms = reclaim_idle_ms
        self._stop = False

    def handle(self, msg: Message) -> str:
        """Execute one message. Returns the final status (for logging/tests)."""
        run = self.repo.claim(msg.run_id)
        if run is None:
            self.queue.ack(msg.id)  # unknown or already finished: duplicate delivery
            return "skipped"
        try:
            req = BacktestRequest.model_validate(run.request)
            series = req.data.build()
            result = run_backtest(series, req.strategy, initial_capital=req.initial_capital)
            self.repo.complete(run.id, result.to_dict(), asdict(result.metrics))
            status = "succeeded"
        except (ValidationError, ValueError) as exc:
            # deterministic input problems: retrying will not help
            self.repo.fail(run.id, f"{type(exc).__name__}: {exc}", retry=False)
            status = "failed"
        except Exception as exc:  # transient/unknown: retry up to max_attempts
            retry = run.attempts < self.max_attempts
            log.exception("run %s crashed (attempt %s)", run.id, run.attempts)
            self.repo.fail(run.id, f"{type(exc).__name__}: {exc}", retry=retry)
            if retry:
                self.queue.enqueue(run.id)
            status = "retrying" if retry else "failed"
        self.queue.ack(msg.id)
        log.info("run %s -> %s", msg.run_id, status)
        return status

    def drain(self, max_messages: int = 1000) -> int:
        """Process everything currently queued (used by memory mode and tests)."""
        done = 0
        while done < max_messages:
            batch = self.queue.consume(self.name, count=10, block_ms=0)
            if not batch:
                break
            for m in batch:
                self.handle(m)
                done += 1
        return done

    def run_forever(self) -> None:
        signal.signal(signal.SIGTERM, lambda *_: self.stop())
        signal.signal(signal.SIGINT, lambda *_: self.stop())
        log.info("worker %s started", self.name)
        last_reclaim = 0.0
        while not self._stop:
            if time.monotonic() - last_reclaim > self.reclaim_idle_ms / 1000:
                for m in self.queue.reclaim_stale(self.name, self.reclaim_idle_ms):
                    self.handle(m)
                last_reclaim = time.monotonic()
            for m in self.queue.consume(self.name, count=4, block_ms=2000):
                self.handle(m)
        log.info("worker %s stopped", self.name)

    def stop(self) -> None:
        self._stop = True


def main() -> None:
    settings = Settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    repo = Repository(settings.database_url)
    repo.create_schema()
    queue = RedisStreamQueue.from_url(settings.redis_url)
    Worker(repo, queue, max_attempts=settings.max_attempts, reclaim_idle_ms=settings.reclaim_idle_ms).run_forever()


if __name__ == "__main__":
    main()
