"""Wake phrase matching for "Hey OmniGen" (Phase 19).

Pure functions: no model, no files, no network. The text comes from Whisper,
so the match is fuzzy ("Omni Gen", "OmniJen" and "omnigen" all count).
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

WAKE_PHRASE = "heyomnigen"  # letters only, lower case
DEFAULT_THRESHOLD = 0.78  # starting guess from one probe run: tune with a real voice
MAX_WAKE_WORDS = 8  # the phrase must be in the first words of an utterance
MAX_COMPACT_CHARS = 60  # never compare very long text (keeps this fast)
_LEADING_PUNCTUATION = " ,.;:!?-"


@dataclass(frozen=True)
class WakeResult:
    is_wake: bool
    score: float
    command: str  # what was said after the wake phrase ("" if nothing)


def compact(text: str) -> str:
    """Lower case, letters only: 'Hey, Omni-Gen!' -> 'heyomnigen'."""
    return re.sub(r"[^a-z]", "", text.lower())


def best_ratio(target: str, text: str) -> float:
    """Best similarity (0 to 1) between target and any piece of text of similar size."""
    smallest = len(target) - 2
    if len(text) < smallest:
        return 0.0  # too short to contain the phrase
    best = 0.0
    for size in range(smallest, len(target) + 3):
        for start in range(len(text) - size + 1):
            piece = text[start:start + size]
            best = max(best, SequenceMatcher(None, target, piece).ratio())
    return best


def parse_utterance(text: str, threshold: float = DEFAULT_THRESHOLD) -> WakeResult:
    """Check whether the utterance starts with the wake phrase and split off the command."""
    words = text.split()
    best = 0.0
    for count in range(1, min(len(words), MAX_WAKE_WORDS) + 1):
        start = compact(" ".join(words[:count]))[:MAX_COMPACT_CHARS]
        score = best_ratio(WAKE_PHRASE, start)
        best = max(best, score)
        if score >= threshold:
            command = " ".join(words[count:]).lstrip(_LEADING_PUNCTUATION).strip()
            return WakeResult(is_wake=True, score=score, command=command)
    return WakeResult(is_wake=False, score=best, command="")


def is_wake(text: str, threshold: float = DEFAULT_THRESHOLD) -> bool:
    return parse_utterance(text, threshold).is_wake