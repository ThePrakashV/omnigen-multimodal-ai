import json

import pytest

from src.workspaces import store

URL = "/api/v1/workspaces"
RULES = json.dumps({"rules": [{"name": "r1", "if_all": ["rain"], "then": "wet"}], "facts": ["rain"]})
SPEC = {
    "nodes": [
        {"id": "a", "type": "input", "config": {"name": "q"}},
        {"id": "b", "type": "output", "config": {"name": "answer"}},
    ],
    "edges": [{"source": "a", "target": "b"}],
}


def _user(client, email) -> dict:
    password = "StrongPass123"
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": email.split("@")[0], "password": password},
    )
    token = client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    me = client.get("/api/v1/users/me", headers=headers).json()
    return {"h": headers, "id": me["id"], "email": email}


@pytest.fixture()
def team(client):
    """An owner, an editor, a viewer and a stranger, with one workspace."""
    owner, editor, viewer, stranger = (
        _user(client, f"{name}@example.com") for name in ("owner", "editor", "viewer", "other")
    )
    space = client.post(URL, headers=owner["h"], json={"name": "Lab"}).json()
    base = f"{URL}/{space['id']}"
    for user, role in ((editor, "editor"), (viewer, "viewer")):
        body = {"email": user["email"], "role": role}
        assert client.post(f"{base}/members", headers=owner["h"], json=body).status_code == 204
    return {"owner": owner, "editor": editor, "viewer": viewer, "stranger": stranger,
            "base": base}


def _note(client, team, who="editor", title="n", text="hello"):
    return client.post(
        f"{team['base']}/items", headers=team[who]["h"], json={"title": title, "text": text}
    )


def test_needs_login(client):
    assert client.get(URL).status_code == 401
    assert client.post(URL, json={"name": "x"}).status_code == 401


def test_each_member_sees_their_role(client, team):
    for who in ("owner", "editor", "viewer"):
        assert client.get(URL, headers=team[who]["h"]).json()[0]["role"] == who
    detail = client.get(team["base"], headers=team["viewer"]["h"]).json()
    assert [m["role"] for m in detail["members"]] == ["owner", "editor", "viewer"]
    assert detail["activity"][0]["action"] == "member_added"


def test_a_stranger_gets_not_found_everywhere(client, team):
    item = _note(client, team).json()
    h, base = team["stranger"]["h"], team["base"]
    assert client.get(URL, headers=h).json() == []
    assert client.get(base, headers=h).status_code == 404
    assert client.delete(base, headers=h).status_code == 404
    assert client.post(f"{base}/items", headers=h,
                       json={"title": "x", "text": ""}).status_code == 404
    assert client.put(f"{base}/items/{item['id']}", headers=h,
                      json={"title": "x", "text": "", "version": 1}).status_code == 404
    assert client.delete(f"{base}/items/{item['id']}", headers=h).status_code == 404
    assert client.post(f"{base}/members", headers=h,
                       json={"email": "other@example.com"}).status_code == 404


def test_viewer_can_read_but_not_write(client, team):
    item = _note(client, team).json()
    h, base = team["viewer"]["h"], team["base"]
    assert client.get(base, headers=h).json()["items"][0]["text"] == "hello"
    assert _note(client, team, "viewer").status_code == 403
    assert client.put(f"{base}/items/{item['id']}", headers=h,
                      json={"title": "x", "text": "", "version": 1}).status_code == 403
    assert client.delete(f"{base}/items/{item['id']}", headers=h).status_code == 403


def test_only_the_owner_manages_members(client, team):
    base, editor, viewer = team["base"], team["editor"], team["viewer"]
    body = {"email": "other@example.com"}
    assert client.post(f"{base}/members", headers=editor["h"], json=body).status_code == 403
    assert client.patch(f"{base}/members/{viewer['id']}", headers=editor["h"],
                        json={"role": "editor"}).status_code == 403
    assert client.delete(f"{base}/members/{viewer['id']}", headers=editor["h"]).status_code == 403
    assert client.delete(base, headers=editor["h"]).status_code == 403


def test_owner_role_is_fixed(client, team):
    base, owner = team["base"], team["owner"]
    path = f"{base}/members/{owner['id']}"
    assert client.patch(path, headers=owner["h"], json={"role": "viewer"}).status_code == 400
    assert client.delete(path, headers=owner["h"]).status_code == 400
    assert client.post(f"{base}/members", headers=owner["h"],
                       json={"email": "editor@example.com"}).status_code == 409
    assert client.post(f"{base}/members", headers=owner["h"],
                       json={"email": "nobody@example.com"}).status_code == 404
    bad = {"email": "other@example.com", "role": "owner"}
    assert client.post(f"{base}/members", headers=owner["h"], json=bad).status_code == 422


def test_role_change_and_leaving(client, team):
    base, owner, viewer = team["base"], team["owner"], team["viewer"]
    client.patch(f"{base}/members/{viewer['id']}", headers=owner["h"], json={"role": "editor"})
    assert _note(client, team, "viewer").status_code == 201
    assert client.delete(f"{base}/members/{viewer['id']}", headers=viewer["h"]).status_code == 204
    assert client.get(base, headers=viewer["h"]).status_code == 404


def test_a_stale_save_is_refused(client, team):
    item = _note(client, team).json()
    path = f"{team['base']}/items/{item['id']}"
    first = client.put(path, headers=team["owner"]["h"],
                       json={"title": "n", "text": "owner text", "version": 1})
    assert first.json()["version"] == 2
    stale = client.put(path, headers=team["editor"]["h"],
                       json={"title": "n", "text": "editor text", "version": 1})
    assert stale.status_code == 409
    detail = client.get(team["base"], headers=team["owner"]["h"]).json()
    assert detail["items"][0]["text"] == "owner text"


def test_editor_deletes_only_own_items(client, team):
    base = team["base"]
    mine = _note(client, team, "editor").json()
    theirs = _note(client, team, "owner").json()
    h = team["editor"]["h"]
    assert client.delete(f"{base}/items/{theirs['id']}", headers=h).status_code == 403
    assert client.delete(f"{base}/items/{mine['id']}", headers=h).status_code == 204
    assert client.delete(f"{base}/items/{theirs['id']}",
                         headers=team["owner"]["h"]).status_code == 204


def test_an_item_id_from_another_workspace_is_not_found(client, team):
    item = _note(client, team).json()
    other = client.post(URL, headers=team["stranger"]["h"], json={"name": "Mine"}).json()
    path = f"{URL}/{other['id']}/items/{item['id']}"
    assert client.delete(path, headers=team["stranger"]["h"]).status_code == 404


def test_rule_sets_are_checked(client, team):
    base, h = team["base"], team["editor"]["h"]
    good = client.post(f"{base}/items", headers=h,
                       json={"kind": "rules", "title": "weather", "text": RULES})
    assert good.status_code == 201
    assert json.loads(good.json()["text"])["rules"][0]["then"] == "wet"
    for text in ("not json", "[]", '{"rules": []}'):
        bad = client.post(f"{base}/items", headers=h,
                          json={"kind": "rules", "title": "x", "text": text})
        assert bad.status_code == 400


def test_share_and_copy_a_workflow(client, team):
    base, editor, viewer = team["base"], team["editor"], team["viewer"]
    saved = client.post("/api/v1/workflows", headers=editor["h"],
                        json={"name": "Echo", "spec": SPEC})
    assert saved.status_code in (200, 201)
    workflow_id = saved.json()["id"]
    # Not my workflow: cannot be shared
    assert client.post(f"{base}/workflows", headers=team["owner"]["h"],
                       json={"workflow_id": workflow_id}).status_code == 404

    shared = client.post(f"{base}/workflows", headers=editor["h"],
                         json={"workflow_id": workflow_id})
    assert shared.status_code == 201
    item_id = shared.json()["id"]
    assert client.put(f"{base}/items/{item_id}", headers=editor["h"],
                      json={"title": "x", "text": "{}", "version": 1}).status_code == 400

    copied = client.post(f"{base}/items/{item_id}/copy-workflow", headers=viewer["h"])
    assert copied.status_code == 201
    mine = client.get("/api/v1/workflows", headers=viewer["h"]).json()
    assert [w["name"] for w in mine] == ["Echo"]
    assert client.post(f"{base}/items/{item_id}/copy-workflow",
                       headers=team["stranger"]["h"]).status_code == 404


def test_limits(client, team, monkeypatch):
    monkeypatch.setattr(store, "MAX_ITEMS", 1)
    monkeypatch.setattr(store, "MAX_OWNED", 1)
    monkeypatch.setattr(store, "MAX_MEMBERS", 3)
    assert _note(client, team).status_code == 201
    assert _note(client, team).status_code == 400
    assert client.post(URL, headers=team["owner"]["h"], json={"name": "2"}).status_code == 400
    assert client.post(f"{team['base']}/members", headers=team["owner"]["h"],
                       json={"email": "other@example.com"}).status_code == 400
    assert client.post(URL, headers=team["editor"]["h"], json={"name": "  "}).status_code == 422
    assert _note(client, team, text="x" * 10_001).status_code == 422


def test_privacy_export_and_delete(client, team):
    _note(client, team, "editor", "editor note", "secret-e")
    _note(client, team, "owner", "owner note", "secret-o")
    export = client.get("/api/v1/security/privacy/export", headers=team["editor"]["h"]).json()
    assert [i["title"] for i in export["workspaces"]["items"]] == ["editor note"]
    assert "secret-o" not in json.dumps(export)

    # A member's delete removes only their own things
    result = client.delete("/api/v1/security/privacy/data", headers=team["editor"]["h"]).json()
    assert result["workspaces"] == 0
    detail = client.get(team["base"], headers=team["owner"]["h"]).json()
    assert [i["title"] for i in detail["items"]] == ["owner note"]
    assert len(detail["members"]) == 2

    # The owner's delete removes the workspace for everybody
    result = client.delete("/api/v1/security/privacy/data", headers=team["owner"]["h"]).json()
    assert result["workspaces"] == 1
    assert client.get(URL, headers=team["viewer"]["h"]).json() == []