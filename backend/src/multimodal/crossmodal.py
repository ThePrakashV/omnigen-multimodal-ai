"""Cross-modal intelligence (Phase 22B-3): spoken words checked against a photo.

Pure functions, no model. The transcript comes from Whisper (Phase 10) and the
detections from YOLO (Phase 8). We only compare the two; we never decide who is
right. "Not detected" means YOLO did not find it, not that it is absent.
"""
from __future__ import annotations

import re

from src.multimodal import qa
from src.multimodal import scene as sc
from src.multimodal.errors import MultimodalInputError

MAX_AUDIO_BYTES = 5 * 1024 * 1024
MAX_NGRAM = 3  # class names have up to 2 words; 3 also allows a leading "a" or "the"
NEGATION_WINDOW = 3  # a negation word within 3 words before an object counts
ARTICLE_WORDS = frozenset({"a", "an", "the", "any", "some"})
NEGATIONS = frozenset(
    {"no", "not", "without", "never", "isn't", "aren't", "don't", "doesn't",
     "didn't", "can't", "cannot", "won't"}
)

LIMITATIONS = [
    "Spoken words are matched to YOLO's 80 class names in English; words such as "
    "orange, mouse or glass can match the wrong meaning.",
    "'Not detected' means YOLO did not find the object, not that it is missing from the photo.",
    "Speech recognition (Whisper) can mishear words, and accuracy was not measured.",
]

_FILLER = re.compile(
    r"^(?:hey|hi|hello|okay|ok|so|um|uh|well|please|can you tell me|could you tell me|"
    r"tell me|i want to know|i would like to know)\b[\s,.…!-]*",
    re.IGNORECASE,
)


def require_speech(transcript: str) -> str:
    text = " ".join((transcript or "").split())
    if not text:
        raise MultimodalInputError("No speech was detected in the audio.")
    return text


def clean_spoken_question(transcript: str) -> str:
    """Remove filler like 'Hey, can you tell me' so the question parser can read it."""
    text = require_speech(transcript).replace(",", " ")
    text = " ".join(text.split())
    while True:
        stripped = re.sub(r"^[\s.…!?-]+", "", text)
        stripped = _FILLER.sub("", stripped).strip()
        if stripped == text:
            break
        text = stripped
    if not text:
        raise MultimodalInputError("No question was found in the speech.")
    return text


def language_notes(language: str) -> list[str]:
    if language == "en":
        return []
    return [
        f"Questions and object words are understood in English only; "
        f"the audio was detected as '{language}'."
    ]


def extract_mentions(text: str) -> list[dict]:
    """Find detector class names in spoken text. Returns [{'label', 'negated'}]."""
    tokens = re.findall(r"[a-z']+", text.lower().replace("’", "'"))
    found: dict[str, bool] = {}  # label -> True while every mention is negated
    i = 0
    while i < len(tokens):
        for size in range(min(MAX_NGRAM, len(tokens) - i), 0, -1):  # longest match first
            label = qa.resolve_label(" ".join(tokens[i : i + size]), set())
            if label:
                # look back from the object word itself, not from a leading "a" or "the"
                start = i + 1 if size > 1 and tokens[i] in ARTICLE_WORDS else i
                window = tokens[max(0, start - NEGATION_WINDOW) : start]
                negated = any(word in NEGATIONS for word in window)
                found[label] = found.get(label, True) and negated
                i += size
                break
        else:
            i += 1
    return [{"label": label, "negated": negated} for label, negated in found.items()]


def compare_mentions(mentions: list[dict], scene: sc.Scene) -> dict:
    """Spoken objects versus detected objects, in five groups."""
    detected = set(scene.counts)
    spoken = {m["label"] for m in mentions}
    positive = [m["label"] for m in mentions if not m["negated"]]
    negated = [m["label"] for m in mentions if m["negated"]]
    result = {
        "confirmed": [x for x in positive if x in detected],
        "mentioned_not_detected": [x for x in positive if x not in detected],
        "detected_not_mentioned": [x for x in scene.counts if x not in spoken],
        "absence_consistent": [x for x in negated if x not in detected],
        "absence_contradicted": [x for x in negated if x in detected],
    }
    parts: list[str] = []
    if not mentions:
        parts.append("No known objects were mentioned.")
    labels = {
        "confirmed": "Matches the photo",
        "mentioned_not_detected": "Mentioned but not detected",
        "absence_consistent": "Said to be absent and not detected",
        "absence_contradicted": "Said to be absent but detected",
        "detected_not_mentioned": "Detected but not mentioned",
    }
    for key, title in labels.items():
        if result[key]:
            parts.append(f"{title}: {', '.join(result[key])}.")
    if not mentions and not scene.counts:
        parts = ["No known objects were mentioned and none were detected."]
    result["summary"] = " ".join(parts)
    return result