from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from thetalab.api import create_app
from thetalab.db import Repository
from thetalab.jobqueue import MemoryQueue
from thetalab.settings import Settings


@pytest.fixture()
def repo(tmp_path) -> Repository:
    r = Repository(f"sqlite:///{tmp_path / 'test.db'}")
    r.create_schema()
    return r


@pytest.fixture()
def client(repo: Repository):
    app = create_app(Settings(queue_backend="memory"), repo=repo, queue=MemoryQueue())
    with TestClient(app) as c:
        yield c
