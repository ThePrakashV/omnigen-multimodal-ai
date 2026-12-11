"""OmniGen's own small MCP server (stdio).

Run by the MCP client as a child process:  python -m src.mcp_tools.server
IMPORTANT: stdout is the protocol channel. Never use print() here.
Every tool is read-only: it takes text and returns text. No files, no network.
"""

import re

from mcp.server.fastmcp import FastMCP

MAX_TEXT_CHARS = 20_000

mcp = FastMCP("omnigen-local")


def _check(text: str) -> str:
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Text is too long (limit {MAX_TEXT_CHARS} characters)")
    return text


@mcp.tool()
def word_count(text: str) -> str:
    """Count the words in a text. Input: the text."""
    return str(len(_check(text).split()))


@mcp.tool()
def text_stats(text: str) -> str:
    """Characters, words, lines and sentences of a text. Input: the text."""
    text = _check(text)
    sentences = len(re.findall(r"[.!?]+(?:\s|$)", text))
    lines = len(text.splitlines())
    return (
        f"characters={len(text)}; words={len(text.split())}; "
        f"lines={lines}; sentences={sentences}"
    )


@mcp.tool()
def title_case(text: str) -> str:
    """Convert a text to Title Case. Input: the text."""
    return _check(text).title()


if __name__ == "__main__":
    mcp.run(transport="stdio")