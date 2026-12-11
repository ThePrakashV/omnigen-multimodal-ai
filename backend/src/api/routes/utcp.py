import math
import re
import unicodedata

from fastapi import APIRouter, Query, Request

from src.schemas.utcp import ReadingTimeResponse, SlugResponse

# This router is public on purpose: it is the "visiting card" (UTCP manual) and two tiny
# tools that only compute on the text they receive. No database, no files, no user data.
router = APIRouter(prefix="/utcp", tags=["UTCP"])

MAX_TEXT_CHARS = 2000
WORDS_PER_MINUTE = 200
TOOLS_PATH = "/api/v1/utcp/tools"


def slugify_text(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")


def reading_minutes(words: int) -> int:
    return math.ceil(words / WORDS_PER_MINUTE) if words else 0


def build_manual(base_url: str) -> dict:
    """The UTCP manual: what tools exist and how a client calls them directly."""
    base = base_url.rstrip("/")

    def tool(name: str, path: str, description: str) -> dict:
        return {
            "name": name,
            "description": description,
            "inputs": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to process."}
                },
                "required": ["text"],
            },
            "outputs": {"type": "object"},
            "tags": ["text"],
            "tool_call_template": {
                "call_template_type": "http",
                "http_method": "GET",
                "url": f"{base}{TOOLS_PATH}/{path}",
                "content_type": "application/json",
            },
        }

    return {
        "manual_version": "1.0.0",
        "utcp_version": "1.0.1",
        "tools": [
            tool("slugify", "slugify", "Turn a text into a URL slug such as hello-world."),
            tool(
                "reading_time",
                "reading-time",
                "Count the words of a text and estimate the reading time in minutes.",
            ),
        ],
    }


@router.get("/manual")
async def utcp_manual(request: Request) -> dict:
    """UTCP discovery endpoint: a client reads this, then calls the tools directly."""
    return build_manual(str(request.base_url))


@router.get("/tools/slugify", response_model=SlugResponse)
async def slugify_tool(
    text: str = Query(min_length=1, max_length=MAX_TEXT_CHARS),
) -> SlugResponse:
    return SlugResponse(slug=slugify_text(text))


@router.get("/tools/reading-time", response_model=ReadingTimeResponse)
async def reading_time_tool(
    text: str = Query(min_length=1, max_length=MAX_TEXT_CHARS),
) -> ReadingTimeResponse:
    words = len(text.split())
    return ReadingTimeResponse(words=words, minutes=reading_minutes(words))