"""Dataset validation for the ML Lab (Phase 23A).

Pure functions: bytes in, a DataFrame and a small profile out. No files, no network
and no models, so everything here is tested without a server.
"""
import csv
import io
import re
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src.core.exceptions import BadRequestError

MAX_NAME_CHARS = 100
MAX_COLUMN_NAME_CHARS = 100
MAX_WARNINGS = 20
HIGH_MISSING_PCT = 50.0
SMALL_DATASET_ROWS = 30
ID_LIKE_MIN_ROWS = 20
ID_LIKE_RATIO = 0.9

_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._ -]")


@dataclass(frozen=True)
class Limits:
    max_bytes: int = 5 * 1024 * 1024
    max_rows: int = 10_000
    max_columns: int = 50


@dataclass
class ColumnInfo:
    name: str
    kind: str  # numeric, boolean or categorical
    missing: int
    missing_pct: float
    unique: int


@dataclass
class DatasetProfile:
    rows: int
    columns: int
    missing_cells: int
    duplicate_rows: int
    column_info: list[ColumnInfo] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ file name
def clean_dataset_name(name: str | None) -> str:
    """Keep only the file name (no folders) and only safe characters."""
    base = (name or "").replace("\\", "/").split("/")[-1]
    base = _UNSAFE_NAME_CHARS.sub("_", base).strip(" .")
    if base.lower().endswith(".csv"):
        stem, ext = base[:-4], ".csv"
    else:
        stem, ext = base, ""
    stem = stem[: MAX_NAME_CHARS - len(".csv")].strip(" .")
    return (stem or "dataset") + ext


def require_csv_name(name: str) -> None:
    if not name.lower().endswith(".csv"):
        raise BadRequestError("Only .csv files are supported")


# ------------------------------------------------------------------- parsing
def _read_header(text: str, limits: Limits) -> list[str]:
    reader = csv.reader(io.StringIO(text))
    try:
        header = next((row for row in reader if row), None)
    except csv.Error as exc:
        raise BadRequestError("Could not read the CSV header") from exc
    if not header:
        raise BadRequestError("The CSV has no header row")

    names = [item.strip() for item in header]
    if len(names) > limits.max_columns:
        raise BadRequestError(f"Too many columns (limit {limits.max_columns})")
    if any(len(item) > MAX_COLUMN_NAME_CHARS for item in names):
        raise BadRequestError(
            f"A column name is too long (limit {MAX_COLUMN_NAME_CHARS} characters)"
        )

    seen: set[str] = set()
    duplicates: list[str] = []
    for item in names:
        if item in seen and item not in duplicates:
            duplicates.append(item)
        seen.add(item)
    if duplicates:
        shown = ", ".join(repr(item) for item in duplicates[:5])
        raise BadRequestError(f"Duplicate column names: {shown}")
    return names


def parse_csv(data: bytes, limits: Limits) -> pd.DataFrame:
    """Bytes to DataFrame, or BadRequestError (HTTP 400) with a plain message."""
    if not data or not data.strip():
        raise BadRequestError("The CSV file is empty")
    if len(data) > limits.max_bytes:
        raise BadRequestError(
            f"The file is too large (limit {limits.max_bytes // (1024 * 1024)} MB)"
        )
    if b"\x00" in data[:4096]:
        raise BadRequestError("File content is not a text CSV")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BadRequestError("CSV must be UTF-8 encoded") from exc

    _read_header(text, limits)
    try:
        # nrows = limit + 1 so "too many rows" is detected without reading everything.
        # index_col=False: a ragged row is an error, never a silent shifted index.
        # ParserWarning (pandas drops extra values) is turned into an error: no silent data loss.
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.ParserWarning)
            frame = pd.read_csv(io.StringIO(text), nrows=limits.max_rows + 1, index_col=False)
    except pd.errors.EmptyDataError as exc:
        raise BadRequestError("The CSV has no data") from exc
    except (pd.errors.ParserError, pd.errors.ParserWarning, ValueError) as exc:
        raise BadRequestError("Could not read this CSV (invalid format)") from exc

    if frame.shape[0] == 0:
        raise BadRequestError("The CSV has a header but no data rows")
    if frame.shape[0] > limits.max_rows:
        raise BadRequestError(f"Too many rows (limit {limits.max_rows:,})")
    if frame.shape[1] > limits.max_columns:
        raise BadRequestError(f"Too many columns (limit {limits.max_columns})")
    frame.columns = [str(item).strip() for item in frame.columns]
    return frame


# ------------------------------------------------------------------- profile
def column_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "categorical"


def _infinite_count(series: pd.Series) -> int:
    values = series.to_numpy(dtype="float64", na_value=np.nan)
    return int(np.isinf(values).sum())


def build_profile(frame: pd.DataFrame) -> DatasetProfile:
    rows = int(frame.shape[0])
    info: list[ColumnInfo] = []
    warnings: list[str] = []

    for name in frame.columns:
        series = frame[name]
        kind = column_kind(series)
        missing = int(series.isna().sum())
        missing_pct = round(missing / rows * 100, 2)
        unique = int(series.nunique(dropna=True))
        info.append(ColumnInfo(name, kind, missing, missing_pct, unique))

        if missing_pct >= HIGH_MISSING_PCT:
            warnings.append(f"Column '{name}' is {missing_pct}% missing")
        if unique <= 1 and rows > 1:
            warnings.append(f"Column '{name}' has only one distinct value")
        if kind == "categorical" and rows >= ID_LIKE_MIN_ROWS and unique >= rows * ID_LIKE_RATIO:
            warnings.append(f"Column '{name}' looks like an ID (almost every value is different)")
        if kind == "numeric":
            infinite = _infinite_count(series)
            if infinite:
                warnings.append(f"Column '{name}' has {infinite} infinite value(s)")

    duplicates = int(frame.duplicated().sum())
    if duplicates:
        warnings.append(f"{duplicates} duplicate row(s)")
    if rows < SMALL_DATASET_ROWS:
        warnings.append(f"Very small dataset ({rows} row(s)): results will be unreliable")

    return DatasetProfile(
        rows=rows,
        columns=int(frame.shape[1]),
        missing_cells=int(frame.isna().sum().sum()),
        duplicate_rows=duplicates,
        column_info=info,
        warnings=warnings[:MAX_WARNINGS],
    )


def validate_csv(data: bytes, limits: Limits) -> tuple[pd.DataFrame, DatasetProfile]:
    frame = parse_csv(data, limits)
    return frame, build_profile(frame)