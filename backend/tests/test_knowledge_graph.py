"""Phase 32C: search, graph, corrections, conflicts and privacy."""

from src.knowledge import service, store
from src.knowledge.facts import Fact
from tests.test_knowledge_api import (  # noqa: F401
    API,
    extract,
    extractor,
    facts,
    login,
    remember,
)

KG = f"{API}/knowledge"
SECURITY = f"{API}/security/privacy"


def seed(client, email: str, *triples) -> tuple[dict, dict[str, int]]:
    """A user with one memory and the given facts. Returns headers and object -> fact id."""
    headers = login(client, email)
    memory_id = remember(client, headers, "Notes about Chennai and Madurai")
    user_id = client.get(f"{API}/users/me", headers=headers).json()["id"]
    store.save_facts(
        user_id,
        "memory",
        str(memory_id),
        "Notes about Chennai and Madurai",
        [Fact(s, "other", p, o, "other") for s, p, o in triples],
    )
    return headers, {f["object"]: f["id"] for f in facts(client, headers)}


def entity_id(client, headers, name: str) -> int:
    found = client.get(f"{KG}/search", params={"q": name}, headers=headers).json()
    return found["items"][0]["id"]


def test_search_is_per_user_and_treats_wildcards_as_text(client, extractor):
    alice, _ = seed(client, "alice@example.com", ("user", "lives_in", "Chennai"))
    bob = login(client, "bob@example.com")

    def search(headers, q):
        return client.get(f"{KG}/search", params={"q": q}, headers=headers).json()["items"]

    assert [e["name"] for e in search(alice, "CHEN")] == ["Chennai"]
    assert search(alice, "%") == []
    assert search(bob, "chen") == []


def test_graph_shows_only_approved_facts_up_to_the_depth(client, extractor):
    alice, ids = seed(
        client,
        "alice@example.com",
        ("user", "works_on", "OmniGen"),
        ("OmniGen", "uses", "FastAPI"),
        ("user", "likes", "Redis"),
    )
    bob = login(client, "bob@example.com")
    url = f"{KG}/entities/{entity_id(client, alice, 'user')}/graph"
    assert client.get(url, headers=alice).json()["edges"] == []
    for name in ("OmniGen", "FastAPI"):
        client.post(f"{KG}/facts/{ids[name]}/approve", headers=alice)

    one = client.get(url, headers=alice).json()
    assert [e["object"] for e in one["edges"]] == ["OmniGen"]
    two = client.get(url, params={"depth": 2}, headers=alice).json()
    assert [e["object"] for e in two["edges"]] == ["OmniGen", "FastAPI"]
    assert client.get(url, headers=bob).status_code == 404
    assert client.get(url, params={"depth": 3}, headers=alice).status_code == 422


def test_conflict_is_listed_and_resolved_with_history(client, extractor):
    alice, ids = seed(
        client,
        "alice@example.com",
        ("user", "lives_in", "Chennai"),
        ("user", "lives_in", "Madurai"),
        ("user", "likes", "Python"),
        ("user", "likes", "Redis"),
    )
    bob = login(client, "bob@example.com")
    [conflict] = client.get(f"{KG}/conflicts", headers=alice).json()["items"]
    assert conflict["predicate"] == "lives_in"
    assert len(conflict["facts"]) == 2
    assert client.get(f"{KG}/conflicts", headers=bob).json()["items"] == []

    keep = f"{KG}/facts/{ids['Madurai']}/keep"
    assert client.post(keep, headers=bob).status_code == 404
    body = client.post(keep, headers=alice).json()
    assert body["kept"]["status"] == "approved"
    assert body["superseded"] == [ids["Chennai"]]
    assert client.get(f"{KG}/conflicts", headers=alice).json()["items"] == []
    assert facts(client, alice, status="superseded")[0]["object"] == "Chennai"
    many = client.post(f"{KG}/facts/{ids['Python']}/keep", headers=alice)
    assert many.status_code == 400


def test_correcting_a_fact_keeps_the_wrong_one_rejected(client, extractor):
    alice, ids = seed(client, "alice@example.com", ("user", "lives_in", "Chennai"))
    bob = login(client, "bob@example.com")
    url = f"{KG}/facts/{ids['Chennai']}"
    assert client.patch(url, json={"object": "X"}, headers=bob).status_code == 404

    new = client.patch(url, json={"object": "Coimbatore"}, headers=alice).json()
    assert (new["object"], new["status"]) == ("Coimbatore", "approved")
    assert len(new["sources"]) == 1
    assert facts(client, alice, status="rejected")[0]["id"] == ids["Chennai"]


def test_bad_corrections_are_refused_and_change_nothing(client, extractor):
    alice, ids = seed(client, "alice@example.com", ("user", "lives_in", "Chennai"))
    url = f"{KG}/facts/{ids['Chennai']}"
    for body in ({}, {"predicate": "hates"}, {"object": "   "}, {"object": "me"},
                 {"object": "someone@example.com"}):
        assert client.patch(url, json=body, headers=alice).status_code == 400, body
    [fact] = facts(client, alice)
    assert (fact["object"], fact["status"]) == ("Chennai", "pending")


def test_privacy_export_and_delete_cover_only_my_graph(client, extractor):
    alice, _ = seed(client, "alice@example.com", ("user", "lives_in", "Chennai"))
    bob, _ = seed(client, "bob@example.com", ("user", "lives_in", "Madurai"))
    exported = client.get(f"{SECURITY}/export", headers=alice).json()
    assert [f["object"] for f in exported["facts"]] == ["Chennai"]

    assert client.delete(f"{SECURITY}/data", headers=alice).json()["facts"] == 1
    assert facts(client, alice) == []
    assert len(facts(client, bob)) == 1
    assert len(client.get(f"{API}/memories", headers=alice).json()) == 1


def test_delete_during_a_job_stops_it(client, extractor):
    alice = login(client, "alice@example.com")
    for word in ("Python", "Redis"):
        remember(client, alice, f"I like {word}")
    user_id = client.get(f"{API}/users/me", headers=alice).json()["id"]
    real_extract = extractor.extract

    async def delete_midway(text, allow_self):
        service.cancel_job(user_id)
        return await real_extract(text, allow_self)

    extractor.extract = delete_midway
    job = extract(client, alice)
    assert (job["status"], job["added"], job["next_offset"]) == ("failed", 0, None)
    assert facts(client, alice) == []