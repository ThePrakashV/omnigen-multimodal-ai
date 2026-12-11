import asyncio
import logging
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger("omnigen.ws")

# Close codes used by OmniGen (4000-4999 are free for application use)
CLOSE_AUTH_FAILED = 1008
CLOSE_TOO_LARGE = 1009
CLOSE_HEARTBEAT_TIMEOUT = 4000
CLOSE_REPLACED = 4001
CLOSE_TOKEN_EXPIRED = 4002


class ConnectionManager:
    """Keeps track of live WebSocket connections, grouped by user."""

    def __init__(self) -> None:
        self._connections: dict[str, list[WebSocket]] = {}
        # One send-lock per socket, so two tasks never write to it at the same moment
        self._send_locks: dict[int, asyncio.Lock] = {}

    @property
    def active_count(self) -> int:
        return sum(len(sockets) for sockets in self._connections.values())

    @property
    def connected_users(self) -> list[str]:
        return list(self._connections.keys())

    async def connect(
        self, websocket: WebSocket, user_id: str, max_per_user: int = 5
    ) -> None:
        """Accept the socket. If the user is over the limit, drop the oldest one."""
        await websocket.accept()
        while True:
            sockets = self._connections.setdefault(user_id, [])
            if len(sockets) < max_per_user:
                break
            oldest = sockets.pop(0)
            logger.info("Replacing oldest connection for user=%s", user_id)
            await self.close(oldest, CLOSE_REPLACED, "Replaced by a newer connection")
        sockets.append(websocket)
        logger.info(
            "WebSocket connected: user=%s, total=%d", user_id, self.active_count
        )

    def disconnect(self, websocket: WebSocket, user_id: str) -> None:
        """Safe to call many times; does nothing if the socket is already removed."""
        self._send_locks.pop(id(websocket), None)
        sockets = self._connections.get(user_id)
        if not sockets or websocket not in sockets:
            return
        sockets.remove(websocket)
        if not sockets:
            del self._connections[user_id]
        logger.info(
            "WebSocket disconnected: user=%s, total=%d", user_id, self.active_count
        )

    async def send(self, websocket: WebSocket, message: dict[str, Any]) -> bool:
        """Send JSON. Never raises; returns False if the client is gone."""
        lock = self._send_locks.setdefault(id(websocket), asyncio.Lock())
        try:
            async with lock:
                await websocket.send_json(message)
            return True
        except Exception:
            logger.debug("WebSocket send failed (client likely gone)", exc_info=True)
            return False

    async def close(self, websocket: WebSocket, code: int, reason: str = "") -> None:
        """Close the socket. Never raises."""
        try:
            await websocket.close(code=code, reason=reason)
        except Exception:
            logger.debug("WebSocket close failed (already closed)", exc_info=True)

    async def send_to_user(self, user_id: str, message: dict[str, Any]) -> int:
        """Send to every connection of one user. Dead sockets are removed."""
        delivered = 0
        for websocket in list(self._connections.get(user_id, [])):
            if await self.send(websocket, message):
                delivered += 1
            else:
                self.disconnect(websocket, user_id)
        return delivered

    async def broadcast(self, message: dict[str, Any]) -> int:
        """Send to every connected user. Returns number of deliveries."""
        delivered = 0
        for user_id in list(self._connections.keys()):
            delivered += await self.send_to_user(user_id, message)
        return delivered


# One shared manager for the whole app
manager = ConnectionManager()