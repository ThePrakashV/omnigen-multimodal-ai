from src.evaluation.dataset import (
    ANSWERABLE,
    DOC_FILENAME,
    DOC_TEXT,
    LARGE_ANSWERABLE,
    LARGE_DOC_TEXT,
    LARGE_SECTIONS,
    LARGE_UNANSWERABLE,
    SUITES,
    UNANSWERABLE,
)
from src.evaluation.metrics import (
    contains_all,
    is_refusal,
    judge_case,
    normalize,
    summarize,
    verdict,
)

CASE = {"id": "q1", "question": "Who founded it?", "expected": [["meera"], ["2017"]]}
SOURCES = [{"filename": DOC_FILENAME, "score": 0.8}]


def _result(kind, passed, source_ok=True, error=None, elapsed=1.0):
    return {
        "id": "x", "kind": kind, "question": "q", "answer": "a", "passed": passed,
        "has_sources": True, "source_ok": source_ok, "error": error, "elapsed_s": elapsed,
    }


# ---------- text helpers ----------

def test_normalize():
    assert normalize("  Hello\n  WORLD \u2019s ") == "hello world 's"


def test_contains_all_true():
    assert contains_all("Meera Raghavan founded it in 2017.", CASE["expected"])


def test_contains_all_false_when_a_group_is_missing():
    assert not contains_all("Meera Raghavan founded it.", CASE["expected"])


def test_contains_all_accepts_any_alternative():
    assert contains_all("You get two hours.", [["2 hours", "two hours"]])


def test_is_refusal_true():
    assert is_refusal("I could not find that in the uploaded documents.")
    assert is_refusal("The phone number is not mentioned.")


def test_is_refusal_false():
    assert not is_refusal("The phone number is 555-0100.")


# ---------- judging one case ----------

def test_judge_answerable_pass():
    result = judge_case(CASE, "answerable", "Meera, 2017 [1]", SOURCES, DOC_FILENAME)
    assert result["passed"] and result["has_sources"] and result["source_ok"]


def test_judge_answerable_wrong_answer():
    result = judge_case(CASE, "answerable", "Nobody knows.", SOURCES, DOC_FILENAME)
    assert not result["passed"]


def test_judge_source_from_another_file_is_not_ok():
    other = [{"filename": "other.txt"}]
    result = judge_case(CASE, "answerable", "Meera, 2017", other, DOC_FILENAME)
    assert result["passed"] and result["has_sources"] and not result["source_ok"]


def test_judge_unanswerable_refusal_passes():
    case = {"id": "u1", "question": "Phone?"}
    result = judge_case(case, "unanswerable", "I could not find it.", SOURCES, DOC_FILENAME)
    assert result["passed"]


def test_judge_unanswerable_made_up_answer_fails():
    case = {"id": "u1", "question": "Phone?"}
    result = judge_case(case, "unanswerable", "Call 555-0100.", SOURCES, DOC_FILENAME)
    assert not result["passed"]


# ---------- summary and verdict ----------

def test_summarize_counts_and_rates():
    results = [
        _result("answerable", True),
        _result("answerable", False),
        _result("unanswerable", True),
        _result("unanswerable", False, error="HTTP 500"),
    ]
    summary = summarize(results)
    assert summary["total"] == 4
    assert summary["errors"] == 1
    assert summary["answer_accuracy"] == 0.5
    assert summary["refusal_rate"] == 0.5
    assert summary["sources_rate"] == 1.0
    assert summary["avg_seconds"] == 1.0


def test_verdict_passes_on_a_good_run():
    results = [_result("answerable", True)] * 5 + [_result("unanswerable", True)] * 2
    ok, reasons = verdict(summarize(results))
    assert ok and reasons == []


def test_verdict_fails_on_low_accuracy_and_errors():
    results = [_result("answerable", False)] * 3 + [_result("unanswerable", True, error="x")]
    ok, reasons = verdict(summarize(results))
    assert not ok
    assert any("accuracy" in r for r in reasons)
    assert any("failed" in r for r in reasons)


# ---------- the golden dataset itself ----------

def test_every_expected_fact_is_really_in_the_document():
    text = normalize(DOC_TEXT)
    for case in ANSWERABLE:
        for group in case["expected"]:
            assert any(normalize(alt) in text for alt in group), case["id"]


def test_unanswerable_topics_are_not_in_the_document():
    text = normalize(DOC_TEXT)
    for case in UNANSWERABLE:
        assert case["topic"] not in text, case["id"]


def test_dataset_ids_are_unique_and_sizes_are_as_planned():
    ids = [c["id"] for c in ANSWERABLE + UNANSWERABLE]
    assert len(ids) == len(set(ids))
    assert len(ANSWERABLE) == 7 and len(UNANSWERABLE) == 3


# ---------- forbidden words and the retrieval check ----------

def test_judge_forbidden_word_fails_an_otherwise_correct_answer():
    case = {"id": "L5", "question": "Minimum order?", "expected": [["250"]], "forbidden": ["400"]}
    good = judge_case(case, "answerable", "It is 250 rupees.", SOURCES, DOC_FILENAME)
    mixed = judge_case(case, "answerable", "250 rupees (or 400 at Harbor).", SOURCES, DOC_FILENAME)
    assert good["passed"] and not mixed["passed"]


def test_judge_retrieval_hit_miss_and_not_checked():
    sources = [{"filename": DOC_FILENAME, "snippet": "Valparo Branch - Delivery\nThe Valparo..."}]
    hit = {"id": "a", "question": "q", "expected": [["x"]], "title": "Valparo Branch - Delivery"}
    miss = {"id": "b", "question": "q", "expected": [["x"]], "title": "Harbor Branch - Delivery"}
    plain = {"id": "c", "question": "q", "expected": [["x"]]}
    assert judge_case(hit, "answerable", "x", sources, DOC_FILENAME)["retrieval_hit"] is True
    assert judge_case(miss, "answerable", "x", sources, DOC_FILENAME)["retrieval_hit"] is False
    assert judge_case(plain, "answerable", "x", sources, DOC_FILENAME)["retrieval_hit"] is None


def test_summarize_retrieval_rate_ignores_cases_without_a_title():
    base = _result("answerable", True)
    results = [
        {**base, "retrieval_hit": True},
        {**base, "retrieval_hit": False},
        {**base, "retrieval_hit": None},
    ]
    summary = summarize(results)
    assert summary["retrieval_total"] == 2
    assert summary["retrieval_rate"] == 0.5


def test_verdict_fails_on_low_retrieval():
    base = _result("answerable", True)
    results = [{**base, "retrieval_hit": False}] * 3 + [_result("unanswerable", True)]
    ok, reasons = verdict(summarize(results))
    assert not ok
    assert any("retrieval" in r for r in reasons)


# ---------- the large golden dataset ----------

def test_large_expected_facts_are_in_the_document():
    text = normalize(LARGE_DOC_TEXT)
    for case in LARGE_ANSWERABLE:
        for group in case["expected"]:
            assert any(normalize(alt) in text for alt in group), case["id"]


def test_large_unanswerable_topics_are_not_in_the_document():
    text = normalize(LARGE_DOC_TEXT)
    for case in LARGE_UNANSWERABLE:
        assert case["topic"] not in text, case["id"]


def test_large_sections_are_sized_so_each_becomes_its_own_chunk():
    # chunk size is 1000: two neighbours must not fit together (each > 500),
    # and one section must not be split (each < 950)
    assert len(LARGE_SECTIONS) == 17
    for section in LARGE_SECTIONS:
        assert 520 < len(section) < 950


def test_large_titles_start_a_section_and_distractors_exist():
    starts = [normalize(section.split("\n", 1)[0]) for section in LARGE_SECTIONS]
    assert len(starts) == len(set(starts))
    text = normalize(LARGE_DOC_TEXT)
    for case in LARGE_ANSWERABLE:
        assert normalize(case["title"]) in starts, case["id"]
        assert any(normalize(word) in text for word in case["forbidden"]) or not case["forbidden"]


def test_suites_are_registered():
    assert set(SUITES) == {"small", "large"}
    assert len(LARGE_ANSWERABLE) == 9 and len(LARGE_UNANSWERABLE) == 3