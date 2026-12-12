"""Scenario format (Phase 35A). The API, the runner and the page use this shape."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Everything a result shows comes from a program's model of the world, not from the world
SIMULATED_NOTE = (
    "SIMULATED result. It comes from a simplified software model, not from a physical "
    "system, and does not promise the same outcome in the real world."
)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Limits(Strict):
    """A run that reaches a limit stops and says which one."""

    max_seconds: float = Field(default=30, ge=1, le=120)
    max_cpu_seconds: float = Field(default=30, ge=1, le=120)
    max_steps: int = Field(default=500_000, ge=100, le=2_000_000)
    max_memory_mb: int = Field(default=200, ge=16, le=1024)


class Gridworld(Strict):
    """An agent learns with Q-learning to walk from the top left to the bottom right."""

    kind: Literal["gridworld"]
    size: int = Field(default=6, ge=3, le=20)
    wall_fraction: float = Field(default=0.15, ge=0, le=0.3)
    slip: float = Field(default=0.0, ge=0, le=0.5)
    episodes: int = Field(default=500, ge=10, le=5000)
    alpha: float = Field(default=0.5, gt=0, le=1)
    gamma: float = Field(default=0.95, ge=0, le=1)
    epsilon: float = Field(default=0.3, ge=0, le=1)


class Bandit(Strict):
    """Which of several slot machines pays best?"""

    kind: Literal["bandit"]
    arms: list[Annotated[float, Field(ge=0, le=1)]] = Field(
        default=[0.2, 0.5, 0.7], min_length=2, max_length=10
    )
    strategy: Literal["epsilon_greedy", "ucb1", "thompson", "random"] = "epsilon_greedy"
    epsilon: float = Field(default=0.1, ge=0, le=1)
    pulls: int = Field(default=2000, ge=10, le=100_000)


class Queue(Strict):
    """Requests arrive at random and wait for a free server."""

    kind: Literal["queue"]
    arrival_rate: float = Field(default=4.0, gt=0, le=1000)
    service_rate: float = Field(default=1.5, gt=0, le=1000)
    servers: int = Field(default=3, ge=1, le=50)
    capacity: int = Field(default=100, ge=0, le=10_000)
    duration: float = Field(default=1000, gt=0, le=100_000)


class Question(Strict):
    question: str = Field(min_length=1, max_length=500)
    expected: str = Field(min_length=1, max_length=200)
    expect_tool: Literal["", "calculator", "current_time"] = ""


class Agent(Strict):
    """The Phase 12 agent answers prepared questions; rules score the answers."""

    kind: Literal["agent"]
    questions: list[Question] = Field(min_length=1, max_length=5)


Scenario = Annotated[Gridworld | Bandit | Queue | Agent, Field(discriminator="kind")]


class Expectation(Strict):
    """A behaviour test on a metric, for example success_rate >= 0.9."""

    metric: str = Field(min_length=1, max_length=40)
    op: Literal[">=", "<="]
    value: float = Field(allow_inf_nan=False)


class Experiment(Strict):
    name: str = Field(min_length=1, max_length=100)
    scenario: Scenario
    seed: int = Field(default=1, ge=0, le=1_000_000)
    # The run is repeated with seed, seed+1, ... to show how much luck matters
    repeats: int = Field(default=3, ge=1, le=10)
    limits: Limits = Field(default_factory=Limits)
    expect: list[Expectation] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def _known_metrics(self):
        known = METRICS[self.scenario.kind]
        for item in self.expect:
            if item.metric not in known:
                raise ValueError(f"Unknown metric '{item.metric}'. Use: {', '.join(known)}")
        return self


METRICS = {
    "gridworld": ("success_rate", "reaches_goal", "path_length", "optimal_length"),
    "bandit": ("mean_reward", "regret", "best_arm_share"),
    "queue": ("mean_wait", "p95_wait", "utilisation", "dropped_share", "served"),
    "agent": ("pass_rate", "tool_rate", "mean_seconds"),
}