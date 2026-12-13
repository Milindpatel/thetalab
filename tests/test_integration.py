"""Integration tests against real Redis / PostgreSQL. Enabled by env vars
(set in CI via service containers); skipped otherwise."""

import os
import uuid

import pytest

from thetalab.db import Repository
from thetalab.jobqueue import RedisStreamQueue
from thetalab.schemas import BacktestRequest
from thetalab.worker import Worker

REDIS_URL = os.getenv("THETALAB_TEST_REDIS_URL")
PG_URL = os.getenv("THETALAB_TEST_DATABASE_URL")
REQ = BacktestRequest.model_validate({"data": {"days": 60}}).model_dump(mode="json")

pytestmark = pytest.mark.integration


@pytest.fixture()
def rqueue():
    if not REDIS_URL:
        pytest.skip("THETALAB_TEST_REDIS_URL not set")
    q = RedisStreamQueue.from_url(REDIS_URL, stream=f"test:{uuid.uuid4()}")
    yield q
    q.r.delete(q.stream)


@pytest.fixture()
def pg_repo():
    if not PG_URL:
        pytest.skip("THETALAB_TEST_DATABASE_URL not set")
    r = Repository(PG_URL)
    r.create_schema()
    return r


def test_redis_stream_roundtrip_and_ack(rqueue):
    rqueue.enqueue("run-1")
    rqueue.enqueue("run-2")
    msgs = rqueue.consume("c1", count=5, block_ms=100)
    assert [m.run_id for m in msgs] == ["run-1", "run-2"]
    assert rqueue.consume("c2", count=5, block_ms=50) == []  # consumer group: no double delivery
    for m in msgs:
        rqueue.ack(m.id)
    assert rqueue.depth() == 0


def test_redis_reclaims_from_dead_consumer(rqueue):
    rqueue.enqueue("run-x")
    taken = rqueue.consume("dead", block_ms=100)
    assert len(taken) == 1
    reclaimed = rqueue.reclaim_stale("alive", min_idle_ms=0)
    assert [m.run_id for m in reclaimed] == ["run-x"]


def test_end_to_end_with_postgres_and_redis(pg_repo, rqueue):
    run = pg_repo.create_run(REQ, "integration")
    rqueue.enqueue(run.id)
    assert Worker(pg_repo, rqueue).drain() == 1
    final = pg_repo.get(run.id)
    assert final.status == "succeeded" and final.metrics["num_trades"] >= 0
    # day-0 equity already reflects entry slippage + commission
    assert 99_000 < final.result["equity_curve"][0]["equity"] <= 100_000
