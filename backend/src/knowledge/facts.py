"""Rules for one extracted fact (Phase 32B). Pure Python: no database, no model.

The LLM's answer is untrusted. A fact is kept only when it has a known predicate, both
names really appear in the source text, and neither name looks like a secret or personal
number.
"""

import json
import re
from dataclasses import dataclass

from src.security.redaction import find_sensitive

PREDICATES = (
    "lives_in",
    "born_in",
    "works_at",
    "studies_at",
    "role_is",
    "works_on",
    "uses",
    "has_skill",
    "likes",
    "knows",
    "part_of",
    "located_in",
    "created",
    "related_to",
)
# Only one current value makes sense for these (conflict handling comes in 32C)
SINGLE_VALUE = ("lives_in", "born_in", "works_at", "role_is")

ENTITY_TYPES = (
    "person", "organization", "place", "project", "technology", "role", "date", "other"
)

# The entity that stands for the owner of the notes ("I", "my", "naan")
SELF_KEY = "user"
_SELF_WORDS = {"i", "me", "my", "myself", "user", "the user", "naan", "nan", "en"}

MAX_NAME = 100
MAX_FACTS_PER_PASSAGE = 10

# Short Tamil/Tanglish endings that may be glued to a name: "Chennaila", "Meena-ku"
_SUFFIX = r"(?:-?(?:la|le|ku|kku|oda|a))?"
_SPACES = re.compile(r"\s+")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class Fact:
    subject: str
    subject_type: str
    predicate: str
    object: str
    object_type: str


def clean_name(value) -> str:
    if not isinstance(value, str):
        return ""
    text = _CONTROL.sub(" ", value)
    return _SPACES.sub(" ", text).strip(" \t\"'`.,;:")


def name_key(name: str) -> str:
    return clean_name(name).casefold()[:MAX_NAME]


def _appears(name: str, text: str) -> bool:
    """Is the name really written in the source text? (stops invented facts)"""
    needle = name_key(name)
    haystack = _SPACES.sub(" ", text).casefold()
    pattern = r"(?<!\w)" + re.escape(needle) + _SUFFIX + r"(?!\w)"
    return re.search(pattern, haystack) is not None


def parse_facts(raw: str, source_text: str, allow_self: bool) -> list[Fact]:
    """Turn the model's JSON into checked facts. Anything doubtful is dropped.

    allow_self: True for saved memories, where "I" means the user. In a document "I" is
    the author, who may be somebody else, so such facts are dropped.
    """
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return []
    items = data.get("facts") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []

    facts: list[Fact] = []
    seen: set[tuple[str, str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        predicate = clean_name(item.get("predicate")).lower()
        if predicate not in PREDICATES:
            continue

        ends = []
        for side in ("subject", "object"):
            name = clean_name(item.get(side))
            kind = clean_name(item.get(f"{side}_type")).lower()
            if kind not in ENTITY_TYPES:
                kind = "other"
            if name.casefold() in _SELF_WORDS:
                if not allow_self:
                    break
                name, kind = SELF_KEY, "person"
            elif (
                not name
                or len(name) > MAX_NAME
                or find_sensitive(name)
                or not _appears(name, source_text)
            ):
                break
            ends.append((name, kind))
        if len(ends) != 2:
            continue

        (subject, subject_type), (obj, object_type) = ends
        triple = (name_key(subject), predicate, name_key(obj))
        if triple[0] == triple[2] or triple in seen:
            continue
        seen.add(triple)
        facts.append(Fact(subject, subject_type, predicate, obj, object_type))
        if len(facts) >= MAX_FACTS_PER_PASSAGE:
            break
    return facts