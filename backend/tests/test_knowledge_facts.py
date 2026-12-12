"""Phase 32B: checks on the model's answer and the Ollama call (no Ollama needed)."""

import asyncio
import json

import httpx
import pytest

from src.core.exceptions import ServiceUnavailableError
from src.knowledge.extractor import FactExtractor
from src.knowledge.facts import parse_facts


def answer(*facts) -> str:
    keys = ("subject", "subject_type", "predicate", "object", "object_type")
    return json.dumps({"facts": [dict(zip(keys, fact)) for fact in facts]})


def test_tanglish_self_fact_with_suffix():
    raw = answer(("naan", "person", "lives_in", "Chennai", "place"))
    facts = parse_facts(raw, "Naan Chennaila irukken", allow_self=True)
    assert [(f.subject, f.predicate, f.object) for f in facts] == [
        ("user", "lives_in", "Chennai")
    ]


@pytest.mark.parametrize(
    "fact",
    [
        ("user", "person", "lives_in", "Mumbai", "place"),  # not in the text
        ("user", "person", "hates", "Chennai", "place"),  # unknown predicate
        ("user", "person", "uses", "Java", "technology"),  # only inside "JavaScript"
        ("user", "person", "knows", "ravi@example.com", "person"),  # personal data
        ("Chennai", "place", "related_to", "chennai", "place"),  # points at itself
    ],
)
def test_doubtful_facts_are_dropped(fact):
    text = "I write JavaScript in Chennai. Mail ravi@example.com"
    assert parse_facts(answer(fact), text, allow_self=True) == []


def test_self_facts_are_dropped_for_documents():
    raw = answer(("I", "person", "lives_in", "Chennai", "place"))
    assert parse_facts(raw, "I live in Chennai", allow_self=False) == []


@pytest.mark.parametrize("raw", ["", "not json", "[]", '{"facts": "x"}', '{"facts": [1]}'])
def test_bad_model_output_gives_no_facts(raw):
    assert parse_facts(raw, "text", allow_self=True) == []


def test_extractor_asks_local_ollama_for_json():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        content = answer(("Meena", "person", "uses", "Django", "technology"))
        return httpx.Response(200, json={"message": {"content": content}})

    extractor = FactExtractor(transport=httpx.MockTransport(handler))
    facts = asyncio.run(extractor.extract("Meena uses Django", allow_self=False))
    assert facts[0].object == "Django"
    assert seen["stream"] is False
    assert seen["format"]["required"] == ["facts"]


def test_missing_model_is_a_clear_error():
    transport = httpx.MockTransport(lambda request: httpx.Response(404))
    with pytest.raises(ServiceUnavailableError, match="ollama pull"):
        asyncio.run(FactExtractor(transport=transport).extract("x", allow_self=True))