import pytest

from thetalab import worker as worker_mod
from thetalab.jobqueue import MemoryQueue
from thetalab.schemas import BacktestRequest
from thetalab.worker import Worker

REQ = BacktestRequest.model_validate({"data": {"days": 60}}).model_dump(mode="json")


def test_success_and_duplicate_delivery_is_idempotent(repo):
    q = MemoryQueue()
    w = Worker(repo, q)
    run = repo.create_run(REQ, None)
    q.enqueue(run.id)
    q.enqueue(run.id)  # duplicate message (at-least-once delivery)
    msgs = q.consume("w", count=2)
    assert [w.handle(m) for m in msgs] == ["succeeded", "skipped"]
    assert repo.get(run.id).attempts == 1 and q.depth() == 0


def test_transient_failure_retries_then_fails(repo, monkeypatch):
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(worker_mod, "run_backtest", boom)
    q = MemoryQueue()
    run = repo.create_run(REQ, None)
    q.enqueue(run.id)
    Worker(repo, q, max_attempts=3).drain()
    final = repo.get(run.id)
    assert calls["n"] == 3 and final.status == "failed" and final.attempts == 3
    assert "disk on fire" in final.error and q.depth() == 0


def test_transient_failure_recovers(repo, monkeypatch):
    real = worker_mod.run_backtest
    state = {"n": 0}

    def flaky(*a, **k):
        state["n"] += 1
        if state["n"] == 1:
            raise ConnectionError("blip")
        return real(*a, **k)

    monkeypatch.setattr(worker_mod, "run_backtest", flaky)
    q = MemoryQueue()
    run = repo.create_run(REQ, None)
    q.enqueue(run.id)
    Worker(repo, q).drain()
    final = repo.get(run.id)
    assert final.status == "succeeded" and final.attempts == 2 and final.error is None


def test_invalid_payload_is_not_retried(repo):
    q = MemoryQueue()
    run = repo.create_run({"data": {"days": 1}}, None)
    q.enqueue(run.id)
    Worker(repo, q).drain()
    final = repo.get(run.id)
    assert final.status == "failed" and final.attempts == 1 and "ValidationError" in final.error


def test_reclaim_redelivers_unacked(repo):
    q = MemoryQueue()
    run = repo.create_run(REQ, None)
    q.enqueue(run.id)
    q.consume("crashed-worker")  # taken but never acked
    assert q.consume("w2") == []
    reclaimed = q.reclaim_stale("w2", 0)
    assert len(reclaimed) == 1 and reclaimed[0].deliveries == 2
    # the crashed worker had not claimed it in the DB yet, so it is still runnable
    assert Worker(repo, q).handle(reclaimed[0]) == "succeeded"


@pytest.mark.parametrize("status", ["succeeded", "failed"])
def test_claim_refuses_finished_runs(repo, status):
    run = repo.create_run(REQ, None)
    if status == "succeeded":
        repo.complete(run.id, {}, {})
    else:
        repo.fail(run.id, "x", retry=False)
    assert repo.claim(run.id) is None
