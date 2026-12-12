"""Phase 35: Simulation Laboratory."""

import asyncio
import math
import threading
import time

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool
from pydantic import ValidationError

from src.db import session as db_session
from src.db.base import Base
from src.db.session import get_db
from src.agents.graph import AgentEngine
from src.ml_lab.datasets import DatasetStore, get_dataset_store
from src.ml_lab.validation import Limits as CsvLimits
from src.ml_lab.preprocessing import PreprocessConfig, prepare
from src.main import app
from src.simulation import executor as executor_module
from src.simulation import export, runner, worlds
from src.simulation.limits import Budget, Stopped
from src.simulation.spec import Experiment, Limits

URL = "/api/v1/simulations"


@pytest.fixture()
def client(client, monkeypatch, tmp_path):
    """A background runner and the API use the database at the same time here.

    The shared in-memory SQLite of conftest.py has only one connection, so closing one
    session can throw away another session's unsaved write. A file database gives each
    session its own connection, like PostgreSQL does.
    """
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}",
                           connect_args={"check_same_thread": False}, poolclass=NullPool)
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_get_db():
        with session_factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(db_session, "SessionLocal", session_factory)
    yield client
    engine.dispose()


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(executor_module, "_executor", None)


def experiment(kind="bandit", **more) -> Experiment:
    scenario = {"kind": kind, **more.pop("scenario", {})}
    return Experiment(name="t", scenario=scenario, **more)


def run(exp: Experiment) -> dict:
    return runner.run_world(exp, threading.Event())


@pytest.mark.parametrize("kind", ["gridworld", "bandit", "queue"])
def test_same_seed_same_result_other_seed_other_result(kind):
    one, two = run(experiment(kind, seed=5)), run(experiment(kind, seed=5))
    assert one == two and one["fingerprint"]
    assert run(experiment(kind, seed=99))["fingerprint"] != one["fingerprint"]
    assert one["note"].startswith("SIMULATED") and len(one["runs"]) == 3
    assert len(one["series"]["points"]) <= 100 and len(one["table"]) <= 1000


def test_gridworld_learns_a_short_path():
    result = run(experiment("gridworld", scenario={"size": 5, "episodes": 800},
                            expect=[{"metric": "reaches_goal", "op": ">=", "value": 1}]))
    assert result["checks"][0]["passed"]
    summary = result["summary"]
    assert summary["path_length"]["median"] == summary["optimal_length"]["median"]


def test_bandit_learning_beats_random():
    def regret(strategy):
        return run(experiment(scenario={"strategy": strategy}))["summary"]["regret"]["median"]

    assert max(regret("ucb1"), regret("thompson"), regret("epsilon_greedy")) < regret("random")


def test_queue_matches_queueing_theory():
    """One server, endless queue: mean wait = rho / (mu - lambda)."""
    result = run(experiment("queue", repeats=5, scenario={
        "arrival_rate": 1, "service_rate": 2, "servers": 1,
        "capacity": 10_000, "duration": 50_000}, limits={"max_seconds": 120, "max_cpu_seconds": 120, "max_steps": 2_000_000}))
    assert math.isclose(result["summary"]["mean_wait"]["median"], 0.5, rel_tol=0.08)
    assert math.isclose(result["summary"]["utilisation"]["median"], 0.5, rel_tol=0.05)


def test_queue_drops_when_full():
    result = run(experiment("queue", scenario={"arrival_rate": 50, "capacity": 0}))
    assert result["summary"]["dropped_share"]["median"] > 0.5


def test_limits_and_cancel_stop_a_run():
    with pytest.raises(Stopped, match="Step"):
        run(experiment(limits={"max_steps": 100}))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Stopped, match="Cancel"):
        runner.run_world(experiment(), cancel)
    budget = Budget(Limits(), threading.Event())
    budget._wall -= 1000
    with pytest.raises(Stopped, match="Time"):
        budget.check()
    budget = Budget(Limits(), threading.Event())
    budget._cpu -= 1000
    with pytest.raises(Stopped, match="CPU"):
        budget.check()


def test_bad_settings_are_refused():
    with pytest.raises(ValidationError):
        experiment("gridworld", scenario={"size": 500})
    with pytest.raises(ValidationError):
        experiment(expect=[{"metric": "nope", "op": ">=", "value": 1}])
    with pytest.raises(ValidationError):
        experiment(limits={"max_seconds": 9999})


def test_csv_loads_in_the_ml_lab(tmp_path):
    result = run(experiment("bandit"))
    datasets = DatasetStore(tmp_path, CsvLimits(5 * 1024 * 1024, 10_000, 50), 5)
    meta = datasets.save(1, "simulated.csv", export.to_csv(result["table"]))
    _meta, frame = datasets.load_frame(1, meta["id"])
    assert prepare(frame, PreprocessConfig(target="reward", task="classification"))


def test_csv_neutralises_formulas():
    assert b"'=1+1" in export.to_csv([{"answer": "=1+1"}])


class Fixed:
    name = "fixed"

    async def complete(self, messages, model=None):
        return '{"action": "final", "answer": "The total is 42"}'


def test_agent_simulation_scores_by_rules():
    exp = experiment("agent", repeats=2, scenario={"questions": [
        {"question": "a", "expected": "42"},
        {"question": "b", "expected": "7", "expect_tool": "calculator"},
    ]})
    result = asyncio.run(runner.run_agent(exp, AgentEngine(), Fixed(), None, 1))
    assert result["summary"]["pass_rate"]["median"] == 0.5
    assert result["summary"]["tool_rate"]["median"] == 0.0
    assert result["fingerprint"] == ""


# ---------- API ----------

def auth(client, email="sim@example.com"):
    password = "StrongPass123"
    client.post("/api/v1/auth/register",
                json={"email": email, "full_name": "Sim Tester", "password": password})
    token = client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def wait(client, headers, run_id):
    for _ in range(600):
        item = client.get(f"{URL}/{run_id}", headers=headers).json()
        if item["status"] != "running":
            return item
        time.sleep(0.01)
    raise AssertionError("simulation did not finish")


def test_api_run_rerun_export_privacy(client, tmp_path):
    datasets = DatasetStore(tmp_path, CsvLimits(5 * 1024 * 1024, 10_000, 50), 5)
    app.dependency_overrides[get_dataset_store] = lambda: datasets
    with client:
        me = auth(client)
        body = {"experiment": experiment().model_dump()}
        first = client.post(URL, json=body, headers=me)
        assert first.status_code == 202
        done = wait(client, me, first.json()["id"])
        assert done["status"] == "done"
        again = client.post(f"{URL}/{done['id']}/rerun", headers=me).json()
        assert wait(client, me, again["id"])["result"]["fingerprint"] == done["result"]["fingerprint"]
        exported = client.post(f"{URL}/{done['id']}/export-ml", headers=me)
        assert exported.status_code == 201 and len(datasets.list_for_user(1)) == 1
        other = auth(client, "other@example.com")
        assert client.get(f"{URL}/{done['id']}", headers=other).status_code == 404
        assert client.delete(f"{URL}/{done['id']}", headers=other).status_code == 404
        export_data = client.get("/api/v1/security/privacy/export", headers=me).json()
        assert len(export_data["simulations"]) == 2
        gone = client.delete("/api/v1/security/privacy/data", headers=me).json()
        assert gone["simulations"] == 2 and client.get(URL, headers=me).json() == []


def test_api_cancel_and_one_at_a_time(client):
    with client:
        me = auth(client)
        slow = experiment("queue", repeats=10, scenario={
            "arrival_rate": 1000, "service_rate": 1000, "duration": 100_000},
            limits={"max_steps": 2_000_000, "max_seconds": 60})
        body = {"experiment": slow.model_dump()}
        first = client.post(URL, json=body, headers=me).json()
        assert client.post(URL, json=body, headers=me).status_code == 409
        assert client.delete(f"{URL}/{first['id']}", headers=me).status_code == 409
        cancelled = client.post(f"{URL}/{first['id']}/cancel", headers=me).json()
        assert cancelled["status"] == "cancelled"