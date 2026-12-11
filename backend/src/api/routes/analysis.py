import asyncio
import logging
import time

from fastapi import APIRouter, Depends, File, UploadFile

from src.analysis.engine import DataEngine, get_data_engine
from src.api.deps import get_current_user
from src.core.exceptions import BadRequestError
from src.models.user import User
from src.schemas.analysis import AnalysisStatus, DataReport
from src.speech.audio_io import clean_filename, read_limited

logger = logging.getLogger("omnigen.analysis")

MAX_CSV_BYTES = 5 * 1024 * 1024

router = APIRouter(
    prefix="/analysis", tags=["Data Analysis"], dependencies=[Depends(get_current_user)]
)


@router.get("/status", response_model=AnalysisStatus)
async def analysis_status(engine: DataEngine = Depends(get_data_engine)) -> dict:
    """Shows the pandas version and the limits."""
    return {**engine.describe(), "max_upload_bytes": MAX_CSV_BYTES}


@router.post("/csv", response_model=DataReport)
async def analyze_csv(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    engine: DataEngine = Depends(get_data_engine),
) -> DataReport:
    """Upload a CSV, get shape, column types, missing values, statistics and correlations."""
    name = clean_filename(file.filename)
    if not name.lower().endswith(".csv"):
        raise BadRequestError("Only .csv files are supported")
    data = await read_limited(file, MAX_CSV_BYTES)
    if not data:
        raise BadRequestError("File is empty")

    started = time.perf_counter()
    report = await asyncio.to_thread(engine.analyze, data)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "CSV analyze: user=%s rows=%s columns=%s ms=%s",
        current_user.id,
        report.rows,
        report.column_count,
        elapsed_ms,
    )
    return report.model_copy(update={"filename": name, "elapsed_ms": elapsed_ms})