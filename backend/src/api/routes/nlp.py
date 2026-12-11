import asyncio
import logging
import time
from collections import Counter

from fastapi import APIRouter, Depends

from src.api.deps import get_current_user
from src.models.user import User
from src.nlp.engine import NlpEngine, get_engine
from src.schemas.nlp import AnalyzeRequest, AnalyzeResponse, EntityRead, NlpStatus

logger = logging.getLogger("omnigen.nlp")

router = APIRouter(prefix="/nlp", tags=["NLP"], dependencies=[Depends(get_current_user)])


@router.get("/status", response_model=NlpStatus)
async def nlp_status(engine: NlpEngine = Depends(get_engine)) -> dict:
    """Shows whether the spaCy model is installed and whether it is already loaded."""
    return engine.describe()


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_text(
    payload: AnalyzeRequest,
    current_user: User = Depends(get_current_user),
    engine: NlpEngine = Depends(get_engine),
) -> AnalyzeResponse:
    """Find names, places, dates and sentences in a text."""
    started = time.perf_counter()
    analysis = await asyncio.to_thread(engine.analyze, payload.text)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "NLP analyze: user=%s chars=%s entities=%s ms=%s",
        current_user.id,
        len(payload.text),
        len(analysis.entities),
        elapsed_ms,
    )
    return AnalyzeResponse(
        char_count=len(payload.text),
        token_count=analysis.token_count,
        sentence_count=len(analysis.sentences),
        sentences=analysis.sentences,
        entities=[
            EntityRead(text=e.text, label=e.label, start=e.start, end=e.end)
            for e in analysis.entities
        ],
        entity_counts=dict(Counter(e.label for e in analysis.entities)),
        elapsed_ms=elapsed_ms,
    )