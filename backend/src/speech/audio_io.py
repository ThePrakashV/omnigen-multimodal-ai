import re

from fastapi import UploadFile

from src.core.exceptions import BadRequestError


def clean_filename(raw: str | None) -> str:
    """Keep only the file name (no folders) and drop control characters."""
    name = (raw or "").replace("\\", "/").split("/")[-1]
    return re.sub(r"[\x00-\x1f\x7f]", "", name).strip()[:150]


async def read_limited(file: UploadFile, limit: int) -> bytes:
    """Read the upload in 1 MB steps and stop as soon as the limit is crossed."""
    parts: list[bytes] = []
    total = 0
    while True:
        part = await file.read(1024 * 1024)
        if not part:
            break
        total += len(part)
        if total > limit:
            raise BadRequestError(f"File is too large (limit {limit:,} bytes)")
        parts.append(part)
    return b"".join(parts)