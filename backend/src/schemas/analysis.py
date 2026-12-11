from typing import Literal

from pydantic import BaseModel


class Histogram(BaseModel):
    edges: list[float]
    counts: list[int]


class NumericStats(BaseModel):
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None


class ValueCount(BaseModel):
    value: str
    count: int


class ColumnReport(BaseModel):
    name: str
    kind: Literal["numeric", "boolean", "text"]
    missing: int
    missing_pct: float
    unique: int
    stats: NumericStats | None = None
    histogram: Histogram | None = None
    top_values: list[ValueCount] = []


class Correlation(BaseModel):
    columns: list[str]
    matrix: list[list[float | None]]


class Preview(BaseModel):
    columns: list[str]
    rows: list[list[str | None]]


class DataReport(BaseModel):
    filename: str = ""
    rows: int
    column_count: int
    duplicate_rows: int
    missing_cells: int
    columns: list[ColumnReport]
    correlation: Correlation | None = None
    preview: Preview
    elapsed_ms: int = 0


class AnalysisStatus(BaseModel):
    pandas_version: str
    max_rows: int
    max_columns: int
    max_upload_bytes: int