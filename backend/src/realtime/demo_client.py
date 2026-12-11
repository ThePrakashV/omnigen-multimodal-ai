"""Manual test client: logs in, opens the WebSocket, sends a few messages.

Run (server must be running):  python -m src.realtime.demo_client
"""

import asyncio
import json
from getpass import getpass

import httpx
import websockets

BASE_HTTP = "http://127.0.0.1:8000/api/v1"
BASE_WS = "ws://127.0.0.1:8000/api/v1/ws"


def get_token(email: str, password: str) -> str:
    response = httpx.post(
        f"{BASE_HTTP}/auth/login",
        data={"username": email, "password": password},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["access_token"]


async def listen(ws) -> None:
    async for raw in ws:
        data = json.loads(raw)
        print("<-", data)
        if data.get("type") == "ping":
            await ws.send(json.dumps({"type": "pong"}))
            print("-> pong (auto reply)")


async def main() -> None:
    email = input("Email: ").strip()
    password = getpass("Password: ")
    token = get_token(email, password)

    async with websockets.connect(f"{BASE_WS}?token={token}") as ws:
        listener = asyncio.create_task(listen(ws))
        await asyncio.sleep(1)
        for message in (
            '{"type": "ping"}',
            '{"type": "echo", "data": "vanakkam"}',
            "this is not json",
            '{"type": "dance"}',
        ):
            print("->", message)
            await ws.send(message)
            await asyncio.sleep(1)
        print("Listening for server pings... Ctrl+C to stop")
        await listener


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Stopped")