import io
import logging
import threading
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from src.core.exceptions import (
    BadRequestError,
    ConflictError,
    OmniGenError,
    ServiceUnavailableError,
)
from src.schemas.analysis import (
    ColumnReport,
    Correlation,
    DataReport,
    Histogram,
    NumericStats,
    Preview,
    ValueCount,
)

logger = logging.getLogger("omnigen.analysis")

MAX_ROWS = 100_000
MAX_COLUMNS = 100
MAX_CORR_COLUMNS = 20
HISTOGRAM_BINS = 10
TOP_VALUES = 5
PREVIEW_ROWS = 5
MAX_TEXT_CHARS = 100


def _num(value) -> float | None:
    """A clean float for JSON: NaN, infinity and missing values become None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, 4)


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
        series
    )


class DataEngine(ABC):
    """Common interface, so routes and tests do not depend on pandas directly."""

    @abstractmethod
    def analyze(self, data: bytes) -> DataReport:
        """Blocking call (CPU work). Routes run it in a worker thread."""

    @abstractmethod
    def describe(self) -> dict:
        """Small status dict for GET /analysis/status."""


class PandasEngine(DataEngine):
    def __init__(self) -> None:
        self._run_lock = threading.Lock()

    def describe(self) -> dict:
        return {
            "pandas_version": pd.__version__,
            "max_rows": MAX_ROWS,
            "max_columns": MAX_COLUMNS,
        }

    @staticmethod
    def _read(data: bytes) -> pd.DataFrame:
        try:
            # nrows = limit + 1, so a huge file is never fully loaded
            df = pd.read_csv(io.BytesIO(data), nrows=MAX_ROWS + 1, encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise BadRequestError("CSV must be UTF-8 encoded") from exc
        except pd.errors.EmptyDataError as exc:
            raise BadRequestError("The CSV has no data") from exc
        except (pd.errors.ParserError, ValueError) as exc:
            logger.warning("CSV could not be parsed: %s", type(exc).__name__)
            raise BadRequestError("Could not read this CSV (invalid format)") from exc

        if df.shape[0] == 0:
            raise BadRequestError("The CSV has a header but no data rows")
        if df.shape[0] > MAX_ROWS:
            raise BadRequestError(f"Too many rows (limit {MAX_ROWS:,})")
        if df.shape[1] > MAX_COLUMNS:
            raise BadRequestError(f"Too many columns (limit {MAX_COLUMNS})")
        df.columns = [str(c) for c in df.columns]
        return df

    @staticmethod
    def _numeric_details(series: pd.Series) -> tuple[NumericStats, Histogram | None]:
        clean = series.replace([np.inf, -np.inf], np.nan).dropna()
        if clean.empty:
            return NumericStats(), None
        values = clean.to_numpy(dtype=float)
        stats = NumericStats(
            min=_num(values.min()),
            max=_num(values.max()),
            mean=_num(values.mean()),
            median=_num(np.median(values)),
            std=_num(values.std(ddof=1)) if values.size > 1 else None,
        )
        counts, edges = np.histogram(values, bins=HISTOGRAM_BINS)
        histogram = Histogram(
            edges=[round(float(e), 4) for e in edges],
            counts=[int(c) for c in counts],
        )
        return stats, histogram

    def _column_report(self, name: str, series: pd.Series, rows: int) -> ColumnReport:
        missing = int(series.isna().sum())
        report = ColumnReport(
            name=name,
            kind="text",
            missing=missing,
            missing_pct=round(missing / rows * 100, 2),
            unique=int(series.nunique(dropna=True)),
        )
        if pd.api.types.is_bool_dtype(series):
            report.kind = "boolean"
        elif _is_numeric(series):
            report.kind = "numeric"
            report.stats, report.histogram = self._numeric_details(series)
            return report

        counts = (
            series.dropna()
            .astype(str)
            .str.slice(0, MAX_TEXT_CHARS)
            .value_counts()
            .head(TOP_VALUES)
        )
        report.top_values = [
            ValueCount(value=str(v), count=int(c)) for v, c in counts.items()
        ]
        return report

    @staticmethod
    def _correlation(df: pd.DataFrame) -> Correlation | None:
        numeric = [c for c in df.columns if _is_numeric(df[c])][:MAX_CORR_COLUMNS]
        if len(numeric) < 2 or df.shape[0] < 2:
            return None
        matrix = df[numeric].replace([np.inf, -np.inf], np.nan).corr()
        return Correlation(
            columns=numeric,
            matrix=[[_num(v) for v in row] for row in matrix.to_numpy()],
        )

    @staticmethod
    def _preview(df: pd.DataFrame) -> Preview:
        rows = [
            [None if pd.isna(v) else str(v)[:MAX_TEXT_CHARS] for v in row]
            for row in df.head(PREVIEW_ROWS).itertuples(index=False, name=None)
        ]
        return Preview(columns=list(df.columns), rows=rows)

    def analyze(self, data: bytes) -> DataReport:
        if not data.strip():
            raise BadRequestError("The CSV file is empty")
        if b"\x00" in data[:4096]:
            raise BadRequestError("File content is not a text CSV")

        # One analysis at a time: a CPU-only laptop cannot run two nicely
        if not self._run_lock.acquire(blocking=False):
            raise ConflictError("Analysis engine is busy. Try again in a moment.")
        try:
            df = self._read(data)
            rows = int(df.shape[0])
            return DataReport(
                rows=rows,
                column_count=int(df.shape[1]),
                duplicate_rows=int(df.duplicated().sum()),
                missing_cells=int(df.isna().sum().sum()),
                columns=[self._column_report(c, df[c], rows) for c in df.columns],
                correlation=self._correlation(df),
                preview=self._preview(df),
            )
        except OmniGenError:
            raise
        except Exception as exc:
            logger.exception("Data analysis failed")
            raise ServiceUnavailableError("Data analysis failed") from exc
        finally:
            self._run_lock.release()


_engine: DataEngine | None = None


def get_data_engine() -> DataEngine:
    """FastAPI dependency. Creates the engine once and reuses it."""
    global _engine
    if _engine is None:
        _engine = PandasEngine()
    return _engine