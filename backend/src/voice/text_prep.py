import re

# Chat answers are Markdown. Reading symbols aloud sounds bad, so this module turns an
# answer into plain sentences. Pure functions only (easy to unit test).

_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`]*)`")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")
_HTML_TAG = re.compile(r"<[^>\n]+>")
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]*", re.MULTILINE)
_BULLET = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+", re.MULTILINE)
_EDGE_UNDERSCORE = re.compile(r"(?<!\w)_+|_+(?!\w)")
_SPACES = re.compile(r"[ \t]+")

# A line that does not end with one of these gets a full stop, so the voice pauses
_END_MARKS = ".!?:;,\u2026\u0964"


def prepare_text(text: str) -> str:
    """Return speakable plain text. Code blocks are skipped, not read aloud."""
    text = _CODE_BLOCK.sub(" ", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    text = _URL.sub(" link ", text)
    text = _HTML_TAG.sub(" ", text)
    text = _HEADING.sub("", text)
    text = _BULLET.sub("", text)
    text = text.replace("`", "").replace("*", "").replace("~", "").replace("|", " ")
    text = _EDGE_UNDERSCORE.sub("", text)

    parts: list[str] = []
    for raw_line in text.splitlines():
        line = _SPACES.sub(" ", raw_line).strip()
        # Skip empty lines and lines with no letters or digits (for example "---")
        if not any(ch.isalnum() for ch in line):
            continue
        if line[-1] not in _END_MARKS:
            line += "."
        parts.append(line)
    return " ".join(parts)