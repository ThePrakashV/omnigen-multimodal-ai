"""Runs experiments in the background, one at a time (Phase 35B)."""

import asyncio
import logging
import threading

from src.core.exceptions import ConflictError, OmniGenError
from src.simulation import runner, store
from src.simulation.limits import Stopped
from src.simulation.spec import Experiment

logger = logging.getLogger("omnigen.simulation")


class SimulationExecutor:
    def __init__(self) -> None:
        self._active: dict[str, tuple[asyncio.Task | None, threading.Event, str]] = {}

    def is_active(self, run_id: str) -> bool:
        return run_id in self._active

    async def start(self, user_id: int, experiment: Experiment, agent_args=None) -> dict:
        """agent_args = (engine, provider, embedder), only for the agent scenario."""
        if self._active:
            raise ConflictError("Another simulation is running. Wait for it or cancel it")
        cancel = threading.Event()
        # Reserve the slot before the first await, so two requests cannot both start
        self._active["starting"] = (None, cancel, "")
        try:
            run = await asyncio.to_thread(store.create, user_id, experiment.model_dump())
        finally:
            del self._active["starting"]
        task = asyncio.create_task(
            self._run(run["id"], user_id, experiment, cancel, agent_args)
        )
        self._active[run["id"]] = (task, cancel, experiment.scenario.kind)
        task.add_done_callback(lambda _: self._active.pop(run["id"], None))
        return run

    async def _run(self, run_id: str, user_id: int, experiment: Experiment,
                   cancel: threading.Event, agent_args) -> None:
        status, result, error = "failed", {}, ""
        try:
            if experiment.scenario.kind == "agent":
                engine, provider, embedder = agent_args
                result = await runner.run_agent(experiment, engine, provider, embedder, user_id)
            else:
                result = await asyncio.to_thread(runner.run_world, experiment, cancel)
            status = "done"
        except Stopped as exc:
            status, error = ("cancelled" if cancel.is_set() else "stopped"), str(exc)
        except asyncio.CancelledError:
            status, error = "cancelled", "Cancelled by the user"
        except OmniGenError as exc:
            error = exc.message
        except Exception:
            logger.exception("Simulation failed: %s", run_id)
            error = "The simulation failed unexpectedly"
        store.finish(run_id, status, result, error)

    async def cancel(self, run_id: str) -> None:
        entry = self._active.get(run_id)
        if entry is None or entry[0] is None:
            return
        task, cancel, kind = entry
        cancel.set()  # a simulation thread notices this at its next check
        if kind == "agent":
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if task.cancelled():  # cancelled before it could start: no end state yet
            store.finish(run_id, "cancelled", {}, "Cancelled by the user")


_executor: SimulationExecutor | None = None


def get_simulation_executor() -> SimulationExecutor:
    """FastAPI dependency."""
    global _executor
    if _executor is None:
        _executor = SimulationExecutor()
    return _executor