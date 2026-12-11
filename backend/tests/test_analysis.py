import pytest

from src.analysis.engine import DataEngine, PandasEngine
from src.api.routes.analysis import get_data_engine
from src.core.exceptions import BadRequestError, ConflictError, ServiceUnavailableError
from src.main import app
from src.schemas.analysis import ColumnReport, DataReport, Preview

CSV = (
    "name,age,city,active\n"
    "Ravi,30,Chennai,True\n"
    "Asha,25,Madurai,False\n"
    "Kumar,,Chennai,True\n"
    "Ravi,30,Chennai,True\n"
).encode()


# ---------- test doubles and helpers ----------

class FakeEngine(DataEngine):
    """Returns a fixed report, so endpoint tests do not need pandas."""

    def __init__(self, error=None):
        self.error = error
        self.calls = 0

    def analyze(self, data):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return DataReport(
            rows=3,
            column_count=1,
            duplicate_rows=0,
            missing_cells=0,
            columns=[
                ColumnReport(
                    name="age", kind="numeric", missing=0, missing_pct=0.0, unique=3
                )
            ],
            preview=Preview(columns=["age"], rows=[["30"], ["25"], ["31"]]),
        )

    def describe(self) -> dict:
        return {"pandas_version": "fake", "max_rows": 10, "max_columns": 5}


@pytest.fixture()
def analysis_client(client):
    fake = FakeEngine()
    app.dependency_overrides[get_data_engine] = lambda: fake
    return client, fake


def _auth_headers(client, email: str = "analysis@example.com") -> dict:
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Analysis Tester", "password": "StrongPass123"},
    )
    response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": "StrongPass123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _post(client, headers, data=CSV, name="people.csv"):
    return client.post(
        "/api/v1/analysis/csv",
        files={"file": (name, data, "text/csv")},
        headers=headers,
    )


def _column(report, name):
    return next(c for c in report.columns if c.name == name)


# ---------- endpoints ----------

def test_analysis_requires_login(client):
    response = client.post(
        "/api/v1/analysis/csv", files={"file": ("a.csv", b"a\n1\n", "text/csv")}
    )
    assert response.status_code == 401


def test_status(analysis_client):
    client, _ = analysis_client
    response = client.get("/api/v1/analysis/status", headers=_auth_headers(client))
    assert response.status_code == 200
    body = response.json()
    assert body["pandas_version"] == "fake"
    assert body["max_upload_bytes"] == 5 * 1024 * 1024


def test_analyze_success(analysis_client):
    client, fake = analysis_client
    response = _post(client, _auth_headers(client), name="folder\\people.csv")
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "people.csv"
    assert body["rows"] == 3
    assert body["columns"][0]["name"] == "age"
    assert isinstance(body["elapsed_ms"], int)
    assert fake.calls == 1


def test_analyze_rejects_non_csv_extension(analysis_client):
    client, fake = analysis_client
    response = _post(client, _auth_headers(client), name="people.xlsx")
    assert response.status_code == 400
    assert fake.calls == 0


def test_analyze_rejects_empty_file(analysis_client):
    client, _ = analysis_client
    assert _post(client, _auth_headers(client), data=b"").status_code == 400


def test_analyze_rejects_too_large_file(analysis_client, monkeypatch):
    client, _ = analysis_client
    monkeypatch.setattr("src.api.routes.analysis.MAX_CSV_BYTES", 10)
    response = _post(client, _auth_headers(client), data=b"x" * 11)
    assert response.status_code == 400
    assert "too large" in response.json()["error"]["message"]


def test_analyze_requires_file(analysis_client):
    client, _ = analysis_client
    response = client.post("/api/v1/analysis/csv", headers=_auth_headers(client))
    assert response.status_code == 422


def test_analyze_engine_busy_returns_409(client):
    app.dependency_overrides[get_data_engine] = lambda: FakeEngine(
        error=ConflictError("Analysis engine is busy")
    )
    assert _post(client, _auth_headers(client)).status_code == 409


def test_analyze_engine_failure_returns_503(client):
    app.dependency_overrides[get_data_engine] = lambda: FakeEngine(
        error=ServiceUnavailableError("Data analysis failed")
    )
    assert _post(client, _auth_headers(client)).status_code == 503


def test_analyze_real_engine_end_to_end(client):
    response = _post(client, _auth_headers(client))
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "people.csv"
    assert body["rows"] == 4
    assert body["column_count"] == 4


# ---------- units (real pandas) ----------

def test_engine_basic_report():
    report = PandasEngine().analyze(CSV)
    assert report.rows == 4
    assert report.column_count == 4
    assert report.duplicate_rows == 1
    assert report.missing_cells == 1

    age = _column(report, "age")
    assert age.kind == "numeric"
    assert age.missing == 1
    assert age.missing_pct == 25.0
    assert age.stats.min == 25.0
    assert age.stats.max == 30.0
    assert age.stats.median == 30.0
    assert age.stats.mean == pytest.approx(28.3333, abs=1e-3)
    assert age.stats.std == pytest.approx(2.8868, abs=1e-3)
    assert sum(age.histogram.counts) == 3

    city = _column(report, "city")
    assert city.kind == "text"
    assert city.top_values[0].value == "Chennai"
    assert city.top_values[0].count == 3

    active = _column(report, "active")
    assert active.kind == "boolean"
    assert active.top_values[0].count == 3

    assert _column(report, "name").unique == 3
    assert report.correlation is None  # only one numeric column
    assert report.preview.columns == ["name", "age", "city", "active"]
    assert len(report.preview.rows) == 4
    assert report.preview.rows[2][1] is None  # the missing age


def test_engine_correlation_of_two_numeric_columns():
    report = PandasEngine().analyze(b"a,b\n1,2\n2,4\n3,6\n4,8\n")
    assert report.correlation.columns == ["a", "b"]
    assert report.correlation.matrix[0][1] == 1.0
    assert report.correlation.matrix[1][0] == 1.0


def test_engine_rejects_empty_and_whitespace():
    with pytest.raises(BadRequestError):
        PandasEngine().analyze(b"")
    with pytest.raises(BadRequestError):
        PandasEngine().analyze(b"   \n  ")


def test_engine_rejects_header_only_csv():
    with pytest.raises(BadRequestError):
        PandasEngine().analyze(b"a,b,c\n")


def test_engine_rejects_too_many_rows(monkeypatch):
    monkeypatch.setattr("src.analysis.engine.MAX_ROWS", 2)
    with pytest.raises(BadRequestError) as info:
        PandasEngine().analyze(b"a\n1\n2\n3\n")
    assert "rows" in info.value.message


def test_engine_rejects_too_many_columns(monkeypatch):
    monkeypatch.setattr("src.analysis.engine.MAX_COLUMNS", 2)
    with pytest.raises(BadRequestError) as info:
        PandasEngine().analyze(b"a,b,c\n1,2,3\n")
    assert "columns" in info.value.message


def test_engine_rejects_non_utf8():
    with pytest.raises(BadRequestError):
        PandasEngine().analyze(b"a,b\n\xff\xfe,1\n")


def test_engine_rejects_binary_content():
    with pytest.raises(BadRequestError):
        PandasEngine().analyze(b"a,b\n\x00\x01,2\n")


def test_engine_constant_column_histogram():
    report = PandasEngine().analyze(b"x\n5\n5\n5\n")
    column = _column(report, "x")
    assert column.stats.min == 5.0
    assert column.stats.std == 0.0
    assert sum(column.histogram.counts) == 3


def test_engine_all_missing_numeric_column():
    report = PandasEngine().analyze(b"a,b\n1,\n2,\n")
    column = _column(report, "b")
    assert column.kind == "numeric"
    assert column.missing == 2
    assert column.stats.mean is None
    assert column.histogram is None


def test_engine_describe():
    info = PandasEngine().describe()
    assert info["max_rows"] == 100_000
    assert info["max_columns"] == 100
    assert info["pandas_version"]