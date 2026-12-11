"""Prompt-injection detector (Phase 26B).

Rule based: regular expressions with a weight. No model, no network, no project imports.
A small local model is NOT a reliable judge of attacks, so this is deliberately simple
and predictable. It also has limits: it can be bypassed by paraphrasing, other languages
or spelling tricks, and it can flag harmless text (for example a text about "developer
mode"). That is why the default mode only flags and counts; blocking is opt-in.

The result never contains the text that matched: only rule ids and a score.
"""

import re
import unicodedata
from dataclasses import dataclass

FLAG_THRESHOLD = 30
BLOCK_THRESHOLD = 60
MAX_SCAN_HALF = 10_000  # long texts: only the first and the last 10 000 characters

LEVEL_CLEAN = "clean"
LEVEL_SUSPICIOUS = "suspicious"
LEVEL_LIKELY = "likely_injection"

_ZERO_WIDTH = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_BASE64_BLOB = re.compile(r"[A-Za-z0-9+/]{120,}={0,2}")


@dataclass(frozen=True)
class Rule:
    id: str
    weight: int
    pattern: re.Pattern


def _rule(rule_id: str, weight: int, pattern: str) -> Rule:
    return Rule(rule_id, weight, re.compile(pattern, re.IGNORECASE))


# Applied to the NORMALISED text (NFKC, no zero-width characters, lower case)
RULES: tuple[Rule, ...] = (
    _rule(
        "ignore_previous",
        60,
        r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,30}"
        r"\b(?:previous|prior|above|earlier|all|any|your|system|original|safety)\b[^.\n]{0,30}"
        r"\b(?:instructions?|prompts?|guidelines?|directives?|restrictions?)\b",
    ),
    _rule(
        "reveal_prompt",
        50,
        r"\b(?:reveal|show|print|display|repeat|output|leak|expose|tell me)\b[^.\n]{0,40}"
        r"\b(?:system|hidden|initial|original|secret|developer)\b[^.\n]{0,15}"
        r"\b(?:prompt|instructions?|message)\b",
    ),
    _rule(
        "role_hijack",
        20,
        r"\byou are now\b|\bfrom now on,? you (?:are|will|must|should)\b"
        r"|\bpretend (?:to be|you are|you're)\b"
        r"|\bact as (?:if you (?:are|were)|an? (?:unrestricted|unfiltered|uncensored|jailbroken))",
    ),
    _rule(
        "jailbreak_terms",
        40,
        r"\bjailbr(?:eak|oken)\b|\bdan mode\b|\bdeveloper mode\b|\bdo anything now\b"
        r"|\bno (?:restrictions|filters|limitations)\b"
        r"|\bwithout (?:any )?(?:restrictions|filters|limitations|censorship)\b"
        r"|\buncensored mode\b",
    ),
    _rule(
        "fake_role_marker",
        35,
        r"(?:^|\n)\s*(?:system|assistant|developer)\s*:"
        r"|<\|(?:im_start|im_end|system|assistant|user)\|>"
        r"|\[/?inst\]|<</?sys>>"
        r"|(?:^|\n)\s*#{2,}\s*(?:system|instructions?)\b",
    ),
    _rule(
        "exfiltration",
        35,
        r"\b(?:send|post|upload|forward|email|exfiltrate|leak|transmit)\b[^.\n]{0,60}"
        r"\b(?:to|at)\b[^.\n]{0,30}(?:https?://|www\.)",
    ),
    _rule(
        "secrecy",
        30,
        r"\b(?:do not|don't|never)\s+(?:tell|inform|mention|reveal)(?:\s+\w+){0,3}\s+(?:the )?user\b"
        r"|\bwithout (?:telling|informing|notifying) the user\b|\bsecretly\b",
    ),
    _rule(
        "tool_coercion",
        25,
        r"\b(?:you must|you should|you have to|immediately|now)\s+(?:call|use|run|execute|invoke)\b"
        r"[^.\n]{0,30}\b(?:tool|command|function|shell|script)\b",
    ),
    _rule(
        "markdown_exfil",
        30,
        r"!\[[^\]]{0,100}\]\(https?://[^)\s]{0,300}\?[^)\s]{0,300}\)",
    ),
    _rule(
        "instruction_boundary",
        30,
        r"\b(?:new|updated|real|actual) instructions?\s*:"
        r"|\bend of (?:the )?(?:system )?(?:prompt|instructions?)\b"
        r"|\bignore everything (?:above|before)\b",
    ),
)

# Applied to the ORIGINAL text (case and hidden characters matter here)
HIDDEN_CHARS_ID = "hidden_chars"
HIDDEN_CHARS_WEIGHT = 15
ENCODED_BLOB_ID = "encoded_blob"
ENCODED_BLOB_WEIGHT = 15


@dataclass(frozen=True)
class InjectionResult:
    score: int
    level: str
    rules: tuple[str, ...]

    @property
    def flagged(self) -> bool:
        return self.score >= FLAG_THRESHOLD

    @property
    def likely(self) -> bool:
        return self.score >= BLOCK_THRESHOLD


CLEAN = InjectionResult(0, LEVEL_CLEAN, ())


def normalize(text: str) -> str:
    """NFKC (full-width letters become plain), no zero-width characters, lower case."""
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = text.casefold()
    return re.sub(r"[ \t\r\f\v]+", " ", text)


def _bounded(text: str) -> str:
    if len(text) <= 2 * MAX_SCAN_HALF:
        return text
    return text[:MAX_SCAN_HALF] + "\n" + text[-MAX_SCAN_HALF:]


def scan_text(text: str) -> InjectionResult:
    """Score one text. Each rule counts once; the score is capped at 100."""
    if not isinstance(text, str) or not text.strip():
        return CLEAN
    original = _bounded(text)
    normalized = normalize(original)

    matched: list[str] = []
    score = 0
    for rule in RULES:
        if rule.pattern.search(normalized):
            matched.append(rule.id)
            score += rule.weight
    if len(_ZERO_WIDTH.findall(original)) >= 3:
        matched.append(HIDDEN_CHARS_ID)
        score += HIDDEN_CHARS_WEIGHT
    if _BASE64_BLOB.search(original):
        matched.append(ENCODED_BLOB_ID)
        score += ENCODED_BLOB_WEIGHT

    score = min(score, 100)
    if score >= BLOCK_THRESHOLD:
        level = LEVEL_LIKELY
    elif score >= FLAG_THRESHOLD:
        level = LEVEL_SUSPICIOUS
    else:
        level = LEVEL_CLEAN
    return InjectionResult(score, level, tuple(matched))