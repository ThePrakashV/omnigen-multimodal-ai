import asyncio
import json
import logging
import time
import uuid

import httpx
import websockets
from websockets.exceptions import WebSocketException

from src.core.config import get_settings
from src.core.exceptions import ServiceUnavailableError
from src.images.base import GeneratedImage, ImageBackend, ImageParams, ProgressCallback
from src.images.workflow import build_workflow

logger = logging.getLogger("omnigen.images")

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# ComfyUI can announce "finished" a moment before its history is updated, so we retry briefly
HISTORY_RETRIES = 10
HISTORY_RETRY_DELAY_SECONDS = 0.5


def _ws_url(base_url: str, client_id: str) -> str:
    root = base_url.rstrip("/")
    if root.startswith("https://"):
        root = "wss://" + root[len("https://") :]
    elif root.startswith("http://"):
        root = "ws://" + root[len("http://") :]
    return f"{root}/ws?clientId={client_id}"


def interpret_message(message, prompt_id: str) -> tuple | None:
    """Understand one ComfyUI WebSocket message about OUR prompt.

    Returns ("progress", value, max), ("done",), ("error", text) or None (ignore).
    """
    if not isinstance(message, dict):
        return None
    kind = message.get("type")
    data = message.get("data")
    if not isinstance(data, dict):
        return None
    message_prompt = data.get("prompt_id")
    if message_prompt is not None and message_prompt != prompt_id:
        return None

    if kind == "progress":
        value = data.get("value")
        maximum = data.get("max")
        if isinstance(value, int) and isinstance(maximum, int) and maximum > 0:
            return ("progress", value, maximum)
        return None
    if kind == "execution_success":
        return ("done",)
    # Older and current ComfyUI versions also end a run with node = null
    if kind == "executing" and "node" in data and data["node"] is None:
        return ("done",)
    if kind == "execution_error":
        text = str(data.get("exception_message") or "Image generation failed in ComfyUI")
        return ("error", text.strip()[:200])
    if kind == "execution_interrupted":
        return ("error", "Image generation was interrupted")
    return None


def pick_image(history, prompt_id: str) -> dict | None:
    """Find the first saved output image in a /history response."""
    entry = history.get(prompt_id) if isinstance(history, dict) else None
    if not isinstance(entry, dict):
        return None
    outputs = entry.get("outputs")
    if not isinstance(outputs, dict):
        return None
    for node_output in outputs.values():
        images = node_output.get("images") if isinstance(node_output, dict) else None
        if not isinstance(images, list):
            continue
        for image in images:
            if (
                isinstance(image, dict)
                and image.get("type", "output") == "output"
                and isinstance(image.get("filename"), str)
            ):
                return {
                    "filename": image["filename"],
                    "subfolder": str(image.get("subfolder", "")),
                    "type": "output",
                }
    return None


def history_error(history, prompt_id: str) -> str | None:
    entry = history.get(prompt_id) if isinstance(history, dict) else None
    status = entry.get("status") if isinstance(entry, dict) else None
    if isinstance(status, dict) and status.get("status_str") == "error":
        return "Image generation failed in ComfyUI"
    return None


def _checkpoint_names(info) -> list[str]:
    try:
        names = info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
    except (KeyError, IndexError, TypeError):
        return []
    if not isinstance(names, list):
        return []
    return [name for name in names if isinstance(name, str)]


def _short_error(response: httpx.Response) -> str:
    try:
        error = response.json().get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error.get("type") or "unknown error")[:200]
        if error:
            return str(error)[:200]
    except Exception:
        pass
    return response.text[:200] or "unknown error"


class ComfyBackend(ImageBackend):
    """Talks to a running ComfyUI server. It never starts or stops ComfyUI itself."""

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        # transport is only for tests (httpx.MockTransport)
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        settings = get_settings()
        timeout = httpx.Timeout(
            settings.comfy_http_timeout_seconds,
            connect=settings.comfy_connect_timeout_seconds,
        )
        return httpx.AsyncClient(
            base_url=settings.comfy_base_url.rstrip("/"),
            timeout=timeout,
            transport=self._transport,
        )

    def _connect(self, client_id: str):
        """Open the ComfyUI progress WebSocket (tests replace this method)."""
        settings = get_settings()
        return websockets.connect(
            _ws_url(settings.comfy_base_url, client_id),
            open_timeout=settings.comfy_connect_timeout_seconds,
            max_size=32 * 1024 * 1024,
        )

    async def describe(self) -> dict:
        settings = get_settings()
        base = {"base_url": settings.comfy_base_url, "checkpoint": settings.comfy_checkpoint}
        try:
            async with self._client() as client:
                response = await client.get("/object_info/CheckpointLoaderSimple")
                response.raise_for_status()
                names = _checkpoint_names(response.json())
        except (httpx.HTTPError, ValueError, OSError):
            return {
                **base,
                "reachable": False,
                "checkpoint_available": False,
                "message": f"ComfyUI is not reachable at {settings.comfy_base_url}. Start it first.",
            }
        available = settings.comfy_checkpoint in names
        message = (
            "Image engine is ready"
            if available
            else f"Checkpoint {settings.comfy_checkpoint} was not found in ComfyUI models/checkpoints"
        )
        return {**base, "reachable": True, "checkpoint_available": available, "message": message}

    async def generate(
        self, params: ImageParams, on_progress: ProgressCallback
    ) -> GeneratedImage:
        settings = get_settings()
        workflow = build_workflow(
            params, settings.comfy_checkpoint, settings.comfy_sampler, settings.comfy_scheduler
        )
        client_id = uuid.uuid4().hex
        deadline = time.monotonic() + settings.comfy_job_timeout_seconds
        prompt_id: str | None = None
        try:
            async with self._client() as client:
                try:
                    # Listen FIRST, then submit, so we cannot miss the first progress message
                    async with self._connect(client_id) as ws:
                        prompt_id = await self._submit(client, workflow, client_id)
                        await self._wait_done(ws, client, prompt_id, on_progress, deadline)
                except (OSError, WebSocketException) as exc:
                    if prompt_id is None:
                        raise ServiceUnavailableError(
                            "Image engine (ComfyUI) is not running. Start it and try again."
                        ) from exc
                    raise ServiceUnavailableError("Lost the connection to ComfyUI") from exc
                return await self._fetch_image(client, prompt_id)
        except asyncio.CancelledError:
            if prompt_id is not None:
                await self._interrupt()
            raise
        except httpx.HTTPError as exc:
            logger.warning("ComfyUI HTTP error: %s", type(exc).__name__)
            raise ServiceUnavailableError("Image engine (ComfyUI) is not reachable") from exc

    async def _submit(self, client: httpx.AsyncClient, workflow: dict, client_id: str) -> str:
        response = await client.post(
            "/prompt", json={"prompt": workflow, "client_id": client_id}
        )
        if response.status_code == 400:
            logger.warning("ComfyUI rejected the workflow: %s", response.text[:1000])
            raise ServiceUnavailableError(
                f"ComfyUI rejected the workflow: {_short_error(response)}"
            )
        response.raise_for_status()
        prompt_id = response.json().get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ServiceUnavailableError("ComfyUI did not return a prompt id")
        return prompt_id

    async def _wait_done(
        self,
        ws,
        client: httpx.AsyncClient,
        prompt_id: str,
        on_progress: ProgressCallback,
        deadline: float,
    ) -> None:
        settings = get_settings()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ServiceUnavailableError("Image generation timed out")
            try:
                raw = await asyncio.wait_for(
                    ws.recv(), timeout=min(settings.comfy_poll_interval_seconds, remaining)
                )
            except asyncio.TimeoutError:
                # Quiet socket: ask the history in case we missed the "done" message
                if await self._check_history(client, prompt_id):
                    return
                continue

            if isinstance(raw, bytes):
                continue  # binary frames are live previews, not needed
            try:
                message = json.loads(raw)
            except ValueError:
                continue
            event = interpret_message(message, prompt_id)
            if event is None:
                continue
            if event[0] == "progress":
                await on_progress(event[1], event[2])
            elif event[0] == "done":
                return
            elif event[0] == "error":
                raise ServiceUnavailableError(event[1])

    async def _check_history(self, client: httpx.AsyncClient, prompt_id: str) -> bool:
        response = await client.get(f"/history/{prompt_id}")
        if response.status_code != 200:
            return False
        try:
            history = response.json()
        except ValueError:
            return False
        error = history_error(history, prompt_id)
        if error:
            raise ServiceUnavailableError(error)
        return pick_image(history, prompt_id) is not None

    async def _fetch_image(self, client: httpx.AsyncClient, prompt_id: str) -> GeneratedImage:
        settings = get_settings()
        ref: dict | None = None
        for _ in range(HISTORY_RETRIES):
            response = await client.get(f"/history/{prompt_id}")
            response.raise_for_status()
            history = response.json()
            error = history_error(history, prompt_id)
            if error:
                raise ServiceUnavailableError(error)
            ref = pick_image(history, prompt_id)
            if ref is not None:
                break
            await asyncio.sleep(HISTORY_RETRY_DELAY_SECONDS)
        if ref is None:
            raise ServiceUnavailableError("ComfyUI finished but returned no image")

        data = bytearray()
        async with client.stream("GET", "/view", params=ref) as view:
            view.raise_for_status()
            async for chunk in view.aiter_bytes():
                data.extend(chunk)
                if len(data) > settings.image_max_download_bytes:
                    raise ServiceUnavailableError("The generated image is too large")
        content = bytes(data)
        if not content.startswith(PNG_SIGNATURE):
            raise ServiceUnavailableError("ComfyUI returned an invalid image")
        return GeneratedImage(data=content, filename=ref["filename"])

    async def _interrupt(self) -> None:
        """Best effort: tell ComfyUI to stop the image that is being made."""
        try:
            async with self._client() as client:
                await client.post("/interrupt")
        except Exception:
            logger.debug("Could not interrupt ComfyUI", exc_info=True)


_backend: ImageBackend | None = None


def get_image_backend() -> ImageBackend:
    """FastAPI dependency. One shared backend object (it holds no connection)."""
    global _backend
    if _backend is None:
        _backend = ComfyBackend()
    return _backend