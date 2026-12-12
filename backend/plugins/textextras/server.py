"""Sample OmniGen plugin: an MCP stdio server with two text tools.

IMPORTANT: stdout is the protocol channel. Never use print() here.
"""

from mcp.server.fastmcp import FastMCP

MAX_TEXT_CHARS = 20_000

mcp = FastMCP("textextras")


def _words(text: str) -> list[str]:
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError("Text is too long")
    return text.split()


@mcp.tool()
def reverse_words(text: str) -> str:
    """Reverse the order of the words."""
    return " ".join(reversed(_words(text)))


@mcp.tool()
def shorten(text: str, max_words: int = 5) -> str:
    """Keep only the first words."""
    words = _words(text)
    short = " ".join(words[: max(1, max_words)])
    return short + " ..." if len(words) > max_words else short


if __name__ == "__main__":
    mcp.run(transport="stdio")