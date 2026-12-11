from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ImageParams:
    """Everything the image engine needs for one picture."""

    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    cfg: float
    seed: int


@dataclass(frozen=True)
class GeneratedImage:
    """The finished picture (PNG bytes) and the file name ComfyUI gave it."""

    data: bytes
    filename: str


# Called as on_progress(current_step, total_steps)
ProgressCallback = Callable[[int, int], Awaitable[None]]


class ImageBackend(ABC):
    """Common interface, so routes and tests do not depend on ComfyUI directly."""

    @abstractmethod
    async def generate(
        self, params: ImageParams, on_progress: ProgressCallback
    ) -> GeneratedImage:
        """Make one image. Raises OmniGenError when the engine fails."""

    @abstractmethod
    async def describe(self) -> dict:
        """Small status dict for GET /images/status. Must never raise."""