"""Job queue abstraction with two backends:

* ``MemoryQueue`` – in-process, used by tests and the single-process dev mode.
* ``RedisStreamQueue`` – Redis Streams + consumer group. Gives at-least-once
  delivery: messages stay in the Pending Entries List until acked, and
  ``reclaim_stale`` (XAUTOCLAIM) hands work from a crashed worker to a live one.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol, cast

import redis


@dataclass(frozen=True)
class Message:
    id: str
    run_id: str
    deliveries: int = 1


class JobQueue(Protocol):
    def enqueue(self, run_id: str) -> str: ...
    def consume(self, consumer: str, count: int = 1, block_ms: int = 1000) -> list[Message]: ...
    def ack(self, message_id: str) -> None: ...
    def reclaim_stale(self, consumer: str, min_idle_ms: int) -> list[Message]: ...
    def depth(self) -> int: ...


class MemoryQueue:
    def __init__(self) -> None:
        self._ready: deque[Message] = deque()
        self._pending: dict[str, Message] = {}
        self._seq = 0
        self._lock = threading.Lock()

    def enqueue(self, run_id: str) -> str:
        with self._lock:
            self._seq += 1
            msg = Message(f"{self._seq}-0", run_id)
            self._ready.append(msg)
            return msg.id

    def consume(self, consumer: str, count: int = 1, block_ms: int = 0) -> list[Message]:
        out: list[Message] = []
        with self._lock:
            while self._ready and len(out) < count:
                m = self._ready.popleft()
                self._pending[m.id] = m
                out.append(m)
        return out

    def ack(self, message_id: str) -> None:
        with self._lock:
            self._pending.pop(message_id, None)

    def reclaim_stale(self, consumer: str, min_idle_ms: int) -> list[Message]:
        with self._lock:
            out = [Message(m.id, m.run_id, m.deliveries + 1) for m in self._pending.values()]
            self._pending = {m.id: m for m in out}
            return out

    def depth(self) -> int:
        return len(self._ready) + len(self._pending)


class RedisStreamQueue:
    def __init__(self, client: redis.Redis, stream: str = "thetalab:backtests", group: str = "workers"):
        self.r = client
        self.stream = stream
        self.group = group
        try:
            self.r.xgroup_create(stream, group, id="0", mkstream=True)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    @classmethod
    def from_url(cls, url: str, **kw: str) -> RedisStreamQueue:
        return cls(redis.Redis.from_url(url, decode_responses=True), **kw)

    def enqueue(self, run_id: str) -> str:
        return str(self.r.xadd(self.stream, {"run_id": run_id}))

    def consume(self, consumer: str, count: int = 1, block_ms: int = 1000) -> list[Message]:
        # Redis treats BLOCK 0 as "wait forever"; we use 0 to mean "don't block"
        resp = cast(
            Any, self.r.xreadgroup(self.group, consumer, {self.stream: ">"}, count=count, block=block_ms or None)
        )
        out: list[Message] = []
        for _stream, entries in resp or []:
            for msg_id, fields in entries:
                out.append(Message(msg_id, fields["run_id"]))
        return out

    def ack(self, message_id: str) -> None:
        pipe = self.r.pipeline()
        pipe.xack(self.stream, self.group, message_id)
        pipe.xdel(self.stream, message_id)
        pipe.execute()

    def reclaim_stale(self, consumer: str, min_idle_ms: int) -> list[Message]:
        resp = cast(
            Any,
            self.r.xautoclaim(self.stream, self.group, consumer, min_idle_time=min_idle_ms, start_id="0-0", count=50),
        )
        entries = resp[1]
        out = []
        for msg_id, fields in entries:
            if fields:  # deleted entries come back as None
                out.append(Message(msg_id, fields["run_id"], deliveries=2))
        return out

    def depth(self) -> int:
        return int(cast(Any, self.r.xlen(self.stream)))
