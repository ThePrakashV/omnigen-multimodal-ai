from datetime import datetime, timedelta, timezone

import pytest

from src.assistant import parser, service

IST = timezone(timedelta(minutes=330))
NOW = datetime(2026, 12, 12, 15, 0, tzinfo=IST)  # a Saturday afternoon
URL = "/api/v1/assistant"


def _headers(client, email="a@example.com") -> dict:
    password = "StrongPass123"
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Task Tester", "password": password},
    )
    token = client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


# ---------- parser ----------

@pytest.mark.parametrize(
    "text,title,delta",
    [
        ("Remind me in 10 minutes to drink water.", "drink water", timedelta(minutes=10)),
        ("remind me to drink water in ten minutes", "drink water", timedelta(minutes=10)),
        ("Remind me in 10 minutes, to drink water.", "drink water", timedelta(minutes=10)),
        ("please remind me after twenty five minutes to stretch", "stretch", timedelta(minutes=25)),
        ("remind me in half an hour about the call", "the call", timedelta(minutes=30)),
        ("remind me in an hour to eat", "eat", timedelta(hours=1)),
        ("remind me in 2 days to pay rent", "pay rent", timedelta(days=2)),
        ("remind me to call mom at 5 pm", "call mom", timedelta(hours=2)),
        ("remind me to call mom at 5:30 p.m.", "call mom", timedelta(hours=2, minutes=30)),
        ("remind me at 17:30 to leave", "leave", timedelta(hours=2, minutes=30)),
        ("remind me tomorrow at 9 am to submit", "submit", timedelta(hours=18)),
        ("remind me at 9 am tomorrow to submit", "submit", timedelta(hours=18)),
        ("remind me to walk at 9 am", "walk", timedelta(hours=18)),
        ("add task buy milk in 1 hour", "buy milk", timedelta(hours=1)),
    ],
)
def test_reminders(text, title, delta):
    command = parser.parse(text, NOW)
    assert (command.kind, command.title, command.due_at) == (parser.ADD, title, NOW + delta)


@pytest.mark.parametrize(
    "text,title",
    [
        ("add task buy milk", "buy milk"),
        ("Create a new to-do: call the bank", "call the bank"),
        ("add eggs to my to do list", "eggs"),
        ("add task read the book at 5 star hotel review", "read the book at 5 star hotel review"),
        ("remind me to renew the licence", "renew the licence"),
        ("add task prepare slides for next week", "prepare slides for next week"),
    ],
)
def test_tasks_without_time(text, title):
    command = parser.parse(text, NOW)
    assert (command.kind, command.title, command.due_at) == (parser.ADD, title, None)


@pytest.mark.parametrize(
    "text",
    [
        "remind me to call at 5",
        "remind me tomorrow to call mom",
        "remind me at 2 pm today to eat",
        "remind me in 0 minutes to eat",
        "remind me in 900 days to eat",
        "remind me at 25:00 to sleep",
        "remind me at 13 pm to sleep",
        "remind me in 5 minutes",
        "remind me to call on Friday at 5 pm",
        "remind me on 15 December to pay",
        "remind me every day at 9 am to walk",
        "remind me tomorrow to call at 5 pm",
        "remind me in one and a half hours to eat",
        "remind me tonight to lock the door",
        "add task call on Monday at 5 pm",
    ],
)
def test_unclear_commands_are_asked_back(text):
    command = parser.parse(text, NOW)
    assert command.kind == parser.ASK and command.message


@pytest.mark.parametrize(
    "text,kind,task_id",
    [
        ("What are my tasks?", parser.LIST, None),
        ("show my open reminders", parser.LIST, None),
        ("list my to-do list", parser.LIST, None),
        ("daily brief", parser.BRIEF, None),
        ("Give me my daily briefing.", parser.BRIEF, None),
        ("What’s on my schedule today?", parser.BRIEF, None),
        ("what do I have today", parser.BRIEF, None),
        ("complete task 3", parser.DONE, 3),
        ("mark task number three as done", parser.DONE, 3),
        ("delete reminder 12", parser.DELETE, 12),
    ],
)
def test_other_commands(text, kind, task_id):
    command = parser.parse(text, NOW)
    assert (command.kind, command.task_id) == (kind, task_id)


@pytest.mark.parametrize(
    "text",
    [
        "what is two plus two",
        "how do I add a task in Jira",
        "tell me about reminders",
        "what are tasks in asyncio",
        "delete the file",
        "remember that I like tea",
        "...",
    ],
)
def test_normal_chat_is_left_alone(text):
    assert parser.parse(text, NOW) is None


# ---------- service ----------

def test_reminder_is_claimed_once(client):
    past = datetime.now(timezone.utc) - timedelta(minutes=1)
    service.add_task(1, "old", past)
    service.add_task(1, "later", past + timedelta(days=1))
    service.add_task(1, "no time")
    service.add_task(2, "other user", past)

    assert [t["title"] for t in service.claim_due(1)] == ["old"]
    assert service.claim_due(1) == []


def test_done_tasks_do_not_remind(client):
    task = service.add_task(1, "old", datetime.now(timezone.utc) - timedelta(minutes=1))
    service.set_done(1, task["id"], True)
    assert service.claim_due(1) == []


def test_replies_use_the_users_time(client):
    assert "today at 5:00 PM" in service.run_command(1, "remind me to call at 5 pm", NOW)
    assert "tomorrow at 9:00 AM" in service.run_command(1, "remind me to walk at 9 am", NOW)
    listing = service.run_command(1, "what are my tasks", NOW)
    assert listing.index("call") < listing.index("walk")


def test_brief(client):
    service.add_task(1, "missed", NOW - timedelta(hours=1))
    service.add_task(1, "soon", NOW + timedelta(hours=1))
    service.add_task(1, "next week", NOW + timedelta(days=7))
    service.add_task(1, "someday")

    brief = service.run_command(1, "daily brief", NOW)

    assert "Saturday, 12 December" in brief
    assert "Overdue" in brief and "missed" in brief
    assert "Later today" in brief and "soon" in brief
    assert "next week" not in brief
    assert "1 task without a time" in brief


def test_open_task_limit(client, monkeypatch):
    monkeypatch.setattr(service, "MAX_OPEN_TASKS", 1)
    service.run_command(1, "add task one", NOW)
    assert "already have 1 open" in service.run_command(1, "add task two", NOW)


def test_cannot_touch_another_users_task(client):
    task = service.add_task(1, "mine")
    assert service.run_command(2, f"delete task {task['id']}", NOW) == "Task not found."
    assert len(service.list_tasks(1)) == 1


# ---------- API ----------

def test_needs_login(client):
    assert client.get(f"{URL}/tasks").status_code == 401
    assert client.post(f"{URL}/command", json={"text": "daily brief"}).status_code == 401


def test_api_flow_and_isolation(client):
    me, other = _headers(client), _headers(client, "b@example.com")
    created = client.post(f"{URL}/tasks", headers=me, json={"title": "  report  "})
    assert created.status_code == 201
    task_id = created.json()["id"]
    assert created.json()["title"] == "report"

    assert client.get(f"{URL}/tasks", headers=other).json() == []
    patch = {"done": True}
    assert client.patch(f"{URL}/tasks/{task_id}", headers=other, json=patch).status_code == 404
    assert client.delete(f"{URL}/tasks/{task_id}", headers=other).status_code == 404
    assert client.patch(f"{URL}/tasks/{task_id}", headers=me, json=patch).json()["done"] is True
    assert client.delete(f"{URL}/tasks/{task_id}", headers=me).status_code == 204


def test_api_rejects_bad_input(client):
    me = _headers(client)
    for body in ({"title": "   "}, {"title": "x" * 201}, {"title": "a", "due_at": "2026-12-12T10:00:00"}):
        assert client.post(f"{URL}/tasks", headers=me, json=body).status_code == 422
    bad = {"text": "daily brief", "tz_offset_minutes": 2000}
    assert client.post(f"{URL}/command", headers=me, json=bad).status_code == 422


def test_api_command_and_due(client):
    me = _headers(client)
    chat = client.post(f"{URL}/command", headers=me, json={"text": "hello there"}).json()
    assert chat == {"handled": False, "reply": ""}

    added = client.post(
        f"{URL}/command", headers=me,
        json={"text": "remind me in 1 second to blink", "tz_offset_minutes": 330},
    ).json()
    assert added["handled"] and "blink" in added["reply"]
    assert client.get(f"{URL}/tasks", headers=me).json()[0]["due_at"].endswith(("Z", "+00:00"))


def test_privacy_export_and_delete_include_tasks(client):
    me = _headers(client)
    client.post(f"{URL}/tasks", headers=me, json={"title": "secret plan"})

    export = client.get("/api/v1/security/privacy/export", headers=me).json()
    assert [t["title"] for t in export["tasks"]] == ["secret plan"]
    assert client.delete("/api/v1/security/privacy/data", headers=me).json()["tasks"] == 1
    assert client.get(f"{URL}/tasks", headers=me).json() == []