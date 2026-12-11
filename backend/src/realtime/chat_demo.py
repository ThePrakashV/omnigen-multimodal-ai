import asyncio
import getpass
import json

import httpx
import websockets

BASE_HTTP = "http://127.0.0.1:8000/api/v1"
BASE_WS = "ws://127.0.0.1:8000/api/v1/ws"


def login(email: str, password: str) -> str:
    response = httpx.post(
        f"{BASE_HTTP}/auth/login",
        data={"username": email, "password": password},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["access_token"]


async def reader(ws, queue: asyncio.Queue) -> None:
    """Reads every frame. Answers server pings, passes everything else to the queue."""
    try:
        async for raw in ws:
            frame = json.loads(raw)
            if frame.get("type") == "ping":
                await ws.send(json.dumps({"type": "pong"}))
            else:
                await queue.put(frame)
    except websockets.ConnectionClosed:
        pass
    finally:
        await queue.put(None)  # signals "connection closed"


async def ask(
    ws,
    queue: asyncio.Queue,
    history: list,
    question: str,
    provider,
    conversation_id,
    use_memory: bool,
) -> bool:
    """Send one question, print the streamed answer. Returns False if connection closed."""
    history.append({"role": "user", "content": question})
    # With a conversation id the server keeps the history: send only the new message
    outgoing = [{"role": "user", "content": question}] if conversation_id else history
    request = {"type": "chat", "id": "demo", "messages": outgoing}
    if provider:
        request["provider"] = provider
    if conversation_id:
        request["conversation_id"] = conversation_id
    if use_memory:
        request["memory"] = True
    await ws.send(json.dumps(request))

    reply = ""
    while True:
        frame = await queue.get()
        if frame is None:
            return False
        kind = frame.get("type")
        if kind == "chat_start":
            tag = " (cached)" if frame.get("cached") else ""
            print(f"[{frame['provider']}{tag}] ", end="", flush=True)
        elif kind == "memory_used":
            notes = "; ".join(
                f"{m['content']} (score {m['score']})" for m in frame["memories"]
            )
            print(f"\n[memory used] {notes}\n", end="", flush=True)
        elif kind == "chat_token":
            print(frame["token"], end="", flush=True)
            reply += frame["token"]
        elif kind == "chat_end":
            print()
            history.append({"role": "assistant", "content": reply})
            return True
        elif kind == "chat_error":
            print(f"\n[error] {frame['code']}: {frame['message']}")
            history.pop()  # remove the question that failed
            return True
        elif kind == "chat_cancelled":
            print("\n[cancelled]")
            history.pop()
            return True


async def main() -> None:
    email = input("Email: ").strip()
    password = getpass.getpass("Password: ")
    provider = input("Provider (Enter = default): ").strip() or None
    use_memory = input("Use long-term memory? (y/N): ").strip().lower() == "y"
    conversation_id = input("Conversation id (Enter = none): ").strip() or None
    token = login(email, password)

    history: list[dict] = []
    async with websockets.connect(f"{BASE_WS}?token={token}") as ws:
        queue: asyncio.Queue = asyncio.Queue()
        pump = asyncio.create_task(reader(ws, queue))
        try:
            await queue.get()  # the "connected" frame
            print("Connected. Type 'exit' to quit.")
            while True:
                question = (await asyncio.to_thread(input, "\nYou: ")).strip()
                if question.lower() in {"exit", "quit"}:
                    break
                if not question:
                    continue
                if not await ask(
                    ws, queue, history, question, provider, conversation_id, use_memory
                ):
                    print("Connection closed by server.")
                    break
        finally:
            pump.cancel()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped")