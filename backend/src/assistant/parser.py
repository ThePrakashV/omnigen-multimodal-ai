"""Turn a short English sentence into a task command (Phase 27). Pure Python, no LLM.

Only sentences that START like a command are matched; everything else returns None and
goes to the normal chat. A time is never guessed: "at 5" without am / pm is asked back.
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

ADD = "add"
LIST = "list"
BRIEF = "brief"
DONE = "done"
DELETE = "delete"
ASK = "ask"  # a command that cannot be run yet: `message` says what is missing

MAX_AHEAD = timedelta(days=365)


@dataclass(frozen=True)
class Command:
    kind: str
    title: str = ""
    due_at: datetime | None = None
    task_id: int | None = None
    message: str = ""


_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
NUMBER_WORDS = {word: value for value, word in enumerate(_ONES)}
for _word, _value in _TENS.items():
    NUMBER_WORDS[_word] = _value
    for _digit in range(1, 10):
        NUMBER_WORDS[f"{_word} {_ONES[_digit]}"] = _value + _digit
        NUMBER_WORDS[f"{_word}-{_ONES[_digit]}"] = _value + _digit
NUMBER_WORDS.update({"a": 1, "an": 1, "sixty": 60})

# Longest first, so "twenty five" wins over "twenty"
_NUMBER = r"(?:\d{1,4}|" + "|".join(sorted(map(re.escape, NUMBER_WORDS), key=len, reverse=True)) + ")"
_UNITS = {
    "second": 1, "sec": 1, "minute": 60, "min": 60,
    "hour": 3600, "hr": 3600, "day": 86400,
}
_RELATIVE = (
    rf"(?:in|after)\s+(?:(?P<half>half\s+an?\s+hour)|"
    rf"(?P<amount>{_NUMBER})\s+(?P<unit>seconds?|secs?|minutes?|mins?|hours?|hrs?|days?))"
)
_ABSOLUTE = (
    rf"(?:(?P<day1>today|tomorrow)\s+)?at\s+(?P<hour>{_NUMBER})(?:[:.](?P<minute>\d{{2}}))?"
    rf"(?:\s*(?P<half_day>a\.?\s?m\.?|p\.?\s?m\.?))?(?:\s+(?P<day2>today|tomorrow))?"
)
# A time counts only at the start or at the end of the sentence
_TIME_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        rf"^{_RELATIVE}(?!\w)",
        rf"(?<!\w){_RELATIVE}$",
        rf"^{_ABSOLUTE}(?!\w)",
        rf"(?<!\w){_ABSOLUTE}$",
    )
]

# Days and repeats that this parser cannot set. Without this check "on Friday at 5 pm"
# would silently become today at 5 pm.
_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
)
_UNSUPPORTED = re.compile(
    r"\b(?:(?:on|next|this|every)\s+(?:mon|tues|wednes|thurs|fri|satur|sun)day|"
    r"next\s+(?:week|month|year)|every\s+(?:day|week|month|morning|evening|night)|daily at|"
    rf"on\s+(?:the\s+)?\d{{1,2}}(?:st|nd|rd|th)?|(?:{_MONTHS})\s+\d{{1,2}}|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS}))\b",
    re.IGNORECASE,
)
# A time was meant but not understood ("in one and a half hours", "tonight")
_TIME_HINT = re.compile(
    r"\b(?:tomorrow|tonight|(?:in|after)\s+.*\b(?:seconds?|minutes?|mins?|hours?|hrs?|days?|weeks?)|"
    r"at\s+\d)\b",
    re.IGNORECASE,
)
# A day word left away from the clock time: "remind me tomorrow to call at 5 pm"
_LOOSE_DAY = re.compile(r"^(?:today|tomorrow|tonight)\b|\b(?:today|tomorrow|tonight)$", re.IGNORECASE)
_HOW_TO_SAY = 'Say for example "in 10 minutes", "at 5 pm" or "tomorrow at 9 am".'

_TASK_WORD = r"(?:tasks?|reminders?|to[\s-]?dos?(?:\s+list)?)"
_PLEASE = r"(?:(?:please|can you|could you)\s+)?"

_REMIND = re.compile(rf"^{_PLEASE}remind me\b(?P<rest>.*)$", re.IGNORECASE)
_ADD = re.compile(
    rf"^{_PLEASE}(?:add|create)\s+(?:a\s+)?(?:new\s+)?(?:task|to[\s-]?do|reminder)\b(?P<rest>.*)$",
    re.IGNORECASE,
)
_ADD_TO_LIST = re.compile(
    rf"^{_PLEASE}add\s+(?P<rest>.+?)\s+to\s+my\s+(?:task|to[\s-]?do)s?(?:\s+list)?$", re.IGNORECASE
)
_LIST = re.compile(
    rf"^{_PLEASE}(?:(?:what are|show|list|read|tell me)\s+(?:me\s+)?(?:all\s+)?)"
    rf"my\s+(?:(?:open|pending)\s+)?{_TASK_WORD}$",
    re.IGNORECASE,
)
_BRIEF = re.compile(
    rf"^{_PLEASE}(?:(?:give me\s+)?(?:(?:my|the|a)\s+)?(?:daily|morning) brief(?:ing)?|brief me|"
    r"what(?:'s| is| do i have)\s+(?:(?:on\s+)?my\s+(?:plan|schedule|agenda)\s+)?(?:for\s+)?today)$",
    re.IGNORECASE,
)
_BY_NUMBER = rf"(?:task|reminder|to[\s-]?do)\s+(?:number\s+|#\s*)?(?P<id>{_NUMBER})"
_DONE = re.compile(
    rf"^{_PLEASE}(?:(?:complete|finish|close)\s+{_BY_NUMBER}|"
    rf"mark\s+{_BY_NUMBER.replace('?P<id>', '?P<id2>')}\s+(?:as\s+)?(?:done|completed?))$",
    re.IGNORECASE,
)
_DELETE = re.compile(rf"^{_PLEASE}(?:delete|remove|cancel)\s+{_BY_NUMBER}$", re.IGNORECASE)


def _number(text: str) -> int:
    text = " ".join(text.lower().split())
    return int(text) if text.isdigit() else NUMBER_WORDS[text]


def _clean(text: str) -> str:
    return text.strip(" \t,;:-!?.")


def _resolve_time(match: re.Match, now: datetime) -> tuple[datetime | None, str]:
    """(due time, "") or (None, question for the user)."""
    groups = match.groupdict()
    if groups.get("half"):
        return now + timedelta(minutes=30), ""
    if groups.get("unit"):
        unit = groups["unit"].lower().rstrip("s")
        seconds = _number(groups["amount"]) * _UNITS[unit]
        if not 0 < seconds <= MAX_AHEAD.total_seconds():
            return None, "Please give a time between one second and one year from now."
        return now + timedelta(seconds=seconds), ""

    hour = _number(groups["hour"])
    minute = int(groups["minute"] or 0)
    half_day = (groups["half_day"] or "").lower().replace(".", "").replace(" ", "")
    day = (groups["day1"] or groups["day2"] or "").lower()
    if hour > 23 or minute > 59 or (half_day and not 1 <= hour <= 12):
        return None, "That is not a valid time."
    if half_day:
        hour = hour % 12 + (12 if half_day == "pm" else 0)
    elif 1 <= hour <= 12:
        return None, 'Please say the time with am or pm, for example "at 5 pm".'

    due = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if day == "tomorrow":
        due += timedelta(days=1)
    elif due <= now:
        if day == "today":
            return None, "That time has already passed today."
        due += timedelta(days=1)
    return due, ""


def _add(rest: str, now: datetime, wants_time: bool) -> Command:
    text = _clean(rest)
    due = None
    loose_day = False
    for pattern in _TIME_PATTERNS:
        match = pattern.search(text)
        if match is None:
            continue
        due, question = _resolve_time(match, now)
        if question:
            return Command(ASK, message=question)
        text = _clean(text[: match.start()] + " " + text[match.end():])
        groups = match.groupdict()
        if "hour" in groups and not (groups["day1"] or groups["day2"]):
            loose_day = _LOOSE_DAY.search(text) is not None
        break

    if (due is not None or wants_time) and _UNSUPPORTED.search(text):
        return Command(
            ASK, message="I can only set today, tomorrow or a time from now. " + _HOW_TO_SAY
        )
    if loose_day or (due is None and wants_time and _TIME_HINT.search(text)):
        return Command(ASK, message="I did not understand the time. " + _HOW_TO_SAY)
    title = _clean(re.sub(r"^(?:to|about|that)\b", "", text, flags=re.IGNORECASE))
    if not title:
        return Command(ASK, message="What should the task be?")
    if len(title) > 200:
        return Command(ASK, message="That task is too long. Please keep it under 200 characters.")
    return Command(ADD, title=title, due_at=due)


def parse(text: str, now: datetime) -> Command | None:
    """`now` is the user's local time with its UTC offset. None = not a task command."""
    sentence = _clean(" ".join(text.replace("’", "'").split()))
    if not sentence:
        return None
    if _LIST.match(sentence):
        return Command(LIST)
    if _BRIEF.match(sentence):
        return Command(BRIEF)
    if match := _DONE.match(sentence):
        return Command(DONE, task_id=_number(match["id"] or match["id2"]))
    if match := _DELETE.match(sentence):
        return Command(DELETE, task_id=_number(match["id"]))
    if match := _REMIND.match(sentence):
        return _add(match["rest"], now, wants_time=True)
    if match := _ADD_TO_LIST.match(sentence):
        return _add(match["rest"], now, wants_time=False)
    if match := _ADD.match(sentence):
        return _add(match["rest"], now, wants_time=False)
    return None