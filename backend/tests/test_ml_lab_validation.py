"""Phase 23A: dataset validation (pure functions, no model, no network)."""
import json

import pytest

from src.core.exceptions import BadRequestError
from src.ml_lab import validation as v

LIMITS = v.Limits(max_bytes=5 * 1024 * 1024, max_rows=100, max_columns=5)


def make_csv(rows: int = 40, extra: str = "") -> bytes:
    lines = ["age,city,active"]
    for i in range(rows):
        lines.append(f"{20 + i},{'Chennai' if i % 2 else 'Madurai'},{'True' if i % 3 else 'False'}")
    return ("\n".join(lines) + "\n" + extra).encode("utf-8")


# ------------------------------------------------------------------- names
def test_clean_name_removes_folders_and_unsafe_characters():
    assert v.clean_dataset_name("..\\..\\secret\\data.csv") == "data.csv"
    assert v.clean_dataset_name("/etc/passwd.csv") == "passwd.csv"
    assert v.clean_dataset_name("my data<>|?.csv") == "my data____.csv"


def test_clean_name_keeps_extension_when_long():
    name = v.clean_dataset_name("a" * 300 + ".csv")
    assert name.endswith(".csv")
    assert len(name) <= v.MAX_NAME_CHARS


def test_clean_name_fallbacks():
    assert v.clean_dataset_name(None) == "dataset"
    assert v.clean_dataset_name("") == "dataset"
    # leading dots are removed, so there is no ".csv" left and the upload is refused later
    assert v.clean_dataset_name("...csv") == "csv"
    with pytest.raises(BadRequestError):
        v.require_csv_name(v.clean_dataset_name("...csv"))
    assert v.clean_dataset_name("DATA.CSV") == "DATA.csv"


def test_require_csv_name():
    v.require_csv_name("data.csv")
    for bad in ("data.xlsx", "data.exe", "data", "data.csv.exe"):
        with pytest.raises(BadRequestError):
            v.require_csv_name(bad)


# ----------------------------------------------------------------- parsing
def test_good_csv_profile():
    frame, profile = v.validate_csv(make_csv(40), LIMITS)
    assert frame.shape == (40, 3)
    assert profile.rows == 40
    assert profile.columns == 3
    assert profile.missing_cells == 0
    assert [c.name for c in profile.column_info] == ["age", "city", "active"]
    assert [c.kind for c in profile.column_info] == ["numeric", "categorical", "boolean"]
    assert profile.column_info[1].unique == 2


def test_profile_is_json_serializable():
    _frame, profile = v.validate_csv(make_csv(40), LIMITS)
    text = json.dumps(profile.to_dict())
    assert '"rows": 40' in text


def test_missing_values_counted():
    data = b"a,b\n" + b"1,x\n" * 20 + b",y\n" * 10
    _frame, profile = v.validate_csv(data, LIMITS)
    assert profile.missing_cells == 10
    assert profile.column_info[0].missing == 10
    assert profile.column_info[0].missing_pct == 33.33


def test_bom_and_blank_first_lines_are_accepted():
    data = b"\xef\xbb\xbf\n\na,b\n" + b"1,2\n3,4\n" * 20
    frame, _profile = v.validate_csv(data, LIMITS)
    assert list(frame.columns) == ["a", "b"]


def test_header_names_are_trimmed():
    frame, _profile = v.validate_csv(b" a , b \n" + b"1,2\n3,4\n" * 20, LIMITS)
    assert list(frame.columns) == ["a", "b"]


@pytest.mark.parametrize(
    "data",
    [b"", b"   \n  \n", b"a,b\n\x00\x01\x02\n", b"\xff\xfe\x00a"],
)
def test_bad_content_is_rejected(data):
    with pytest.raises(BadRequestError):
        v.validate_csv(data, LIMITS)


def test_non_utf8_is_rejected():
    with pytest.raises(BadRequestError, match="UTF-8"):
        v.validate_csv("a,b\nCaf\u00e9,1\n".encode("latin-1"), LIMITS)


def test_header_only_is_rejected():
    with pytest.raises(BadRequestError, match="no data rows"):
        v.validate_csv(b"a,b\n", LIMITS)


def test_too_large_is_rejected():
    small = v.Limits(max_bytes=50, max_rows=100, max_columns=5)
    with pytest.raises(BadRequestError, match="too large"):
        v.validate_csv(make_csv(40), small)


def test_row_limit_is_exact():
    v.validate_csv(make_csv(100), LIMITS)
    with pytest.raises(BadRequestError, match="Too many rows"):
        v.validate_csv(make_csv(101), LIMITS)


def test_column_limit():
    header = ",".join(f"c{i}" for i in range(6))
    row = ",".join("1" for _ in range(6))
    with pytest.raises(BadRequestError, match="Too many columns"):
        v.validate_csv((header + "\n" + row + "\n").encode(), LIMITS)


def test_duplicate_column_names_rejected():
    with pytest.raises(BadRequestError, match="Duplicate column names"):
        v.validate_csv(b"a,b,a\n1,2,3\n", LIMITS)
    with pytest.raises(BadRequestError, match="Duplicate column names"):
        v.validate_csv(b'a,"a"\n1,2\n', LIMITS)


def test_long_column_name_rejected():
    name = "x" * (v.MAX_COLUMN_NAME_CHARS + 1)
    with pytest.raises(BadRequestError, match="too long"):
        v.validate_csv(f"{name},b\n1,2\n".encode(), LIMITS)


def test_extra_values_in_every_row_are_an_error_not_silent_loss():
    with pytest.raises(BadRequestError, match="invalid format"):
        v.validate_csv(b"a,b\n1,2,3\n4,5,6\n", LIMITS)


def test_extra_value_in_one_row_is_an_error():
    with pytest.raises(BadRequestError, match="invalid format"):
        v.validate_csv(b"a,b\n1,2\n4,5,6\n", LIMITS)


# ---------------------------------------------------------------- warnings
def test_warning_constant_column():
    data = b"a,b\n" + b"1,x\n" * 40
    _frame, profile = v.validate_csv(data, LIMITS)
    assert any("only one distinct value" in w for w in profile.warnings)


def test_warning_high_missing():
    data = b"a,b\n" + b"1,\n" * 30 + b"2,y\n" * 10
    _frame, profile = v.validate_csv(data, LIMITS)
    assert any("'b' is 75.0% missing" in w for w in profile.warnings)


def test_warning_id_like_column():
    lines = ["id,value"] + [f"user{i},{i % 7}" for i in range(40)]
    _frame, profile = v.validate_csv("\n".join(lines).encode(), LIMITS)
    assert any("'id' looks like an ID" in w for w in profile.warnings)


def test_warning_duplicates_and_small_dataset():
    data = b"a,b\n1,2\n1,2\n3,4\n"
    _frame, profile = v.validate_csv(data, LIMITS)
    assert profile.duplicate_rows == 1
    assert any("duplicate row" in w for w in profile.warnings)
    assert any("Very small dataset (3 row(s))" in w for w in profile.warnings)


def test_warning_infinite_values():
    data = b"a,b\n" + b"1,2\n3,4\n" * 20 + b"5,inf\n"
    _frame, profile = v.validate_csv(data, LIMITS)
    assert any("infinite" in w for w in profile.warnings)


def test_clean_dataset_has_no_warnings():
    _frame, profile = v.validate_csv(make_csv(40), LIMITS)
    assert profile.warnings == []


def test_warning_list_is_capped():
    cols = 60
    limits = v.Limits(max_columns=100, max_rows=100)
    header = ",".join(f"c{i}" for i in range(cols))
    row = ",".join("1" for _ in range(cols))
    data = (header + "\n" + "\n".join([row] * 40) + "\n").encode()
    _frame, profile = v.validate_csv(data, limits)
    assert len(profile.warnings) == v.MAX_WARNINGS