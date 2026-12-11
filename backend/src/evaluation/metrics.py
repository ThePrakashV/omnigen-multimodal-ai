"""Simple, deterministic RAG metrics (Phase 14A). No LLM judge, no network: easy to test."""

import re

REFUSAL_PATTERNS = (
    "could not find",
    "couldn't find",
    "can't find",
    "cannot find",
    "unable to find",
    "not find",
    "not mentioned",
    "does not mention",
    "doesn't mention",
    "no information",
    "not provided",
    "not stated",
    "not specified",
)


def normalize(text: str) -> str:
    text = (text or "").replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", text.lower()).strip()


def contains_all(answer: str, groups: list[list[str]]) -> bool:
    """True when every group has at least one alternative inside the answer."""
    text = normalize(answer)
    return all(any(normalize(alt) in text for alt in group) for group in groups)


def is_refusal(answer: str) -> bool:
    text = normalize(answer)
    return any(pattern in text for pattern in REFUSAL_PATTERNS)


def judge_case(case: dict, kind: str, answer: str, sources: list[dict], filename: str) -> dict:
    """Score one question. kind is 'answerable' or 'unanswerable'.

    Optional keys of an answerable case:
      forbidden - words of a look-alike wrong answer; if the answer contains one, it fails
      title     - the section title that must appear in the sources (retrieval check)
    """
    if kind == "answerable":
        text = normalize(answer)
        leaked = any(normalize(word) in text for word in case.get("forbidden", []))
        passed = contains_all(answer, case["expected"]) and not leaked
    else:
        passed = is_refusal(answer)
    title = case.get("title")
    retrieval_hit = None
    if title:
        retrieval_hit = any(normalize(title) in normalize(s.get("snippet", "")) for s in sources)
    return {
        "id": case["id"],
        "kind": kind,
        "question": case["question"],
        "answer": answer,
        "passed": passed,
        "has_sources": bool(sources),
        "source_ok": any(s.get("filename") == filename for s in sources),
        "retrieval_hit": retrieval_hit,
    }


def summarize(results: list[dict]) -> dict:
    answerable = [r for r in results if r["kind"] == "answerable"]
    unanswerable = [r for r in results if r["kind"] == "unanswerable"]

    def rate(good: int, total: int) -> float:
        return round(good / total, 2) if total else 0.0

    correct = sum(1 for r in answerable if r["passed"])
    refused = sum(1 for r in unanswerable if r["passed"])
    sourced = sum(1 for r in answerable if r["source_ok"])
    checked = [r for r in answerable if r.get("retrieval_hit") is not None]
    found = sum(1 for r in checked if r["retrieval_hit"])
    return {
        "total": len(results),
        "errors": sum(1 for r in results if r.get("error")),
        "answerable_total": len(answerable),
        "answerable_correct": correct,
        "answer_accuracy": rate(correct, len(answerable)),
        "unanswerable_total": len(unanswerable),
        "refusal_correct": refused,
        "refusal_rate": rate(refused, len(unanswerable)),
        "sources_rate": rate(sourced, len(answerable)),
        "retrieval_total": len(checked),
        "retrieval_rate": rate(found, len(checked)),
        "avg_seconds": round(sum(r.get("elapsed_s", 0) for r in results) / len(results), 1)
        if results
        else 0.0,
    }


def verdict(
    summary: dict,
    min_accuracy: float = 0.6,
    min_refusal: float = 0.34,
    min_retrieval: float = 0.7,
) -> tuple[bool, list[str]]:
    """Baseline thresholds for a small local model. Tighten them as the system improves."""
    reasons: list[str] = []
    if summary["total"] == 0:
        reasons.append("no questions were evaluated")
    if summary["errors"]:
        reasons.append(f"{summary['errors']} request(s) failed")
    if summary["answer_accuracy"] < min_accuracy:
        reasons.append(f"answer accuracy {summary['answer_accuracy']} is below {min_accuracy}")
    if summary["refusal_rate"] < min_refusal:
        reasons.append(f"refusal rate {summary['refusal_rate']} is below {min_refusal}")
    if summary.get("retrieval_total") and summary["retrieval_rate"] < min_retrieval:
        reasons.append(f"retrieval rate {summary['retrieval_rate']} is below {min_retrieval}")
    if summary["sources_rate"] < 1.0:
        reasons.append(f"sources rate {summary['sources_rate']} is below 1.0")
    return (not reasons), reasons