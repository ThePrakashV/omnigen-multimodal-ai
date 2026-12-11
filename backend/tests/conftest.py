import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import src.models  # noqa: F401
from src.cache import redis_client
from src.db import session as db_session
from src.db.base import Base
from src.db.session import get_db
from src.main import app


def _slice(items: list, start: int, stop: int) -> list:
    """Redis-style inclusive slice (negative numbers count from the end)."""
    length = len(items)
    if start < 0:
        start = max(length + start, 0)
    if stop < 0:
        stop = length + stop
    return items[start : stop + 1]


class FakeRedis:
    """Tiny in-memory stand-in for redis.asyncio.Redis.

    It does not depend on an event loop, so it works with TestClient
    (which starts a new loop for requests). Set fail=True to simulate Redis being down.
    """

    def __init__(self) -> None:
        self.data: dict = {}
        self.ttl: dict = {}
        self.fail = False

    def _check(self) -> None:
        if self.fail:
            raise RedisConnectionError("fake redis is down")

    async def ping(self) -> bool:
        self._check()
        return True

    async def get(self, key: str):
        self._check()
        value = self.data.get(key)
        if value is None or isinstance(value, str):
            return value
        return str(value)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self._check()
        self.data[key] = value
        if ex is not None:
            self.ttl[key] = ex
        return True

    async def incr(self, key: str) -> int:
        self._check()
        self.data[key] = int(self.data.get(key, 0)) + 1
        return self.data[key]

    async def delete(self, *keys: str) -> int:
        self._check()
        removed = 0
        for key in keys:
            if key in self.data:
                del self.data[key]
                removed += 1
            self.ttl.pop(key, None)
        return removed

    async def rpush(self, key: str, *values: str) -> int:
        self._check()
        items = self.data.setdefault(key, [])
        items.extend(values)
        return len(items)

    async def lrange(self, key: str, start: int, stop: int) -> list:
        self._check()
        return _slice(list(self.data.get(key, [])), start, stop)

    async def ltrim(self, key: str, start: int, stop: int) -> bool:
        self._check()
        if key in self.data:
            self.data[key] = _slice(self.data[key], start, stop)
        return True

    async def expire(self, key: str, seconds: int) -> bool:
        self._check()
        self.ttl[key] = seconds
        return True


@pytest.fixture(autouse=True)
def fake_redis(monkeypatch):
    """Every test gets a fresh fake Redis, so tests never touch the real one."""
    fake = FakeRedis()
    monkeypatch.setattr(redis_client, "_client", fake)
    return fake


@pytest.fixture()
def client(monkeypatch):
    """Test client backed by an in-memory SQLite DB (real Postgres untouched)."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    # Code that opens its own session (long-term memory) must also use the test DB
    monkeypatch.setattr(db_session, "SessionLocal", TestingSession)
    yield TestClient(app)
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()