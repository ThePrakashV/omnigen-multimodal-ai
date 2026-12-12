"""Phase 25B: change ONE setting at a time and compare speed and answer quality.

Run from omnigen\\backend with the venv active (no server, Docker or Redis needed):
    python -m src.research.experiments            (all, takes long on a CPU)
    python -m src.research.experiments threads    (one group: threads, context, topk, chunk)

It does not change any setting of the app. It prints the .env lines that were faster
without losing answers; you decide whether to add them. Last line: RESULT: PASS / FAIL.
"""

import argparse
import sys

import httpx
import numpy as np

from src.core.config import get_settings
from src.evaluation.dataset import LARGE_DOC_FILENAME, LARGE_DOC_TEXT
from src.evaluation.metrics import judge_case, summarize
from src.rag import service, store
from src.rag.chunker import split_sections
from src.rag.embedder import OllamaEmbedder
from src.rag.extractor import Section
from src.research import hard_cases
from src.research import ollama_bench as ob
from src.schemas.chat import ChatMessage

# A new value must be at least this much faster to be worth a setting
MIN_GAIN = 0.10
GROUPS = {
    "threads": [("num_thread", 4), ("num_thread", 6), ("num_thread", 12)],
    "context": [("num_ctx", 2048), ("num_ctx", 8192)],
    "topk": [("top_k", 2), ("top_k", 6)],
    "chunk": [("chunk_size", 600), ("chunk_size", 1500)],
}
ENV_NAMES = {
    "num_thread": "OLLAMA_NUM_THREAD",
    "num_ctx": "OLLAMA_NUM_CTX",
    "top_k": "RAG_TOP_K",
    "chunk_size": "RAG_CHUNK_SIZE",
}


def embed(client: httpx.Client, texts: list[str], prefix: str) -> np.ndarray:
    model = get_settings().ollama_embed_model
    response = client.post(
        "/api/embed", json={"model": model, "input": [prefix + text for text in texts]}
    )
    if response.status_code != 200:
        raise ob.BenchError(f"embedding failed (ollama pull {model})")
    vectors = np.asarray(response.json()["embeddings"], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)


def build_index(client: httpx.Client, chunk_size: int) -> tuple[list, np.ndarray]:
    """Chunk the test document like an upload would, with the given chunk size."""
    settings = get_settings()
    old = settings.rag_chunk_size
    settings.rag_chunk_size = chunk_size
    try:
        chunks = split_sections([Section(text=LARGE_DOC_TEXT, page=None)])
    finally:
        settings.rag_chunk_size = old
    return chunks, embed(client, [c.text for c in chunks], OllamaEmbedder.DOC_PREFIX)


def run_variant(
    client: httpx.Client, model: str, values: dict, index: tuple, limit: int | None = None
) -> dict:
    """Ask every question once with these values and score the answers."""
    chunks, vectors = index
    options = {k: values[k] for k in ("num_ctx", "num_thread") if k in values}
    results, runs = [], []
    ob.timed_chat(client, model, [{"role": "user", "content": "Hi"}], options)  # load first
    cases = [("answerable", c) for c in hard_cases.ANSWERABLE]
    cases += [("unanswerable", c) for c in hard_cases.UNANSWERABLE]
    for kind, case in cases[:limit]:
        query = embed(client, [case["question"]], OllamaEmbedder.QUERY_PREFIX)[0]
        scores = vectors @ query
        best = np.argsort(scores)[::-1][: values["top_k"]]
        hits = [
            store.Hit("eval", LARGE_DOC_FILENAME, None, chunks[i].text, float(scores[i]))
            for i in best
        ]
        messages, used = service.build_rag_messages(
            [ChatMessage(role="user", content=case["question"])], case["question"], hits
        )
        run = ob.timed_chat(client, model, [m.model_dump() for m in messages], options)
        # The whole chunk, not the 200-character snippet of the app: with another chunk
        # size the section title is not always at the start of a chunk
        sources = [{"filename": h.filename, "snippet": h.text} for h in used]
        result = judge_case(case, kind, run["answer"], sources, LARGE_DOC_FILENAME)
        result.update(elapsed_s=run["total_s"], error=None)
        results.append(result)
        runs.append(run)
    summary = summarize(results)
    return {
        "values": values,
        "answer_accuracy": summary["answer_accuracy"],
        "refusal_rate": summary["refusal_rate"],
        "retrieval_rate": summary["retrieval_rate"],
        "median_total_s": ob.median_of(runs, "total_s"),
        "median_first_token_s": ob.median_of(runs, "first_token_s"),
        "failed": [r["id"] for r in results if not r["passed"]],
    }


def is_better(baseline: dict, candidate: dict) -> bool:
    """No lost answers, and faster; or more correct answers without being much slower."""
    quality = ("answer_accuracy", "refusal_rate", "retrieval_rate")
    if any(candidate[key] < baseline[key] for key in quality):
        return False
    faster = candidate["median_total_s"] < baseline["median_total_s"] * (1 - MIN_GAIN)
    more_correct = candidate["answer_accuracy"] > baseline["answer_accuracy"]
    not_slower = candidate["median_total_s"] <= baseline["median_total_s"] * (1 + MIN_GAIN)
    return faster or (more_correct and not_slower)


def recommend(baseline: dict, variants: list[tuple[str, int, dict]]) -> list[str]:
    """At most one .env line per setting: the best of the values that beat the baseline."""
    best: dict[str, tuple[int, dict]] = {}
    for name, value, result in variants:
        if not is_better(baseline, result):
            continue
        rank = (result["answer_accuracy"], -result["median_total_s"])
        current = best.get(name)
        if current is None or rank > (current[1]["answer_accuracy"], -current[1]["median_total_s"]):
            best[name] = (value, result)
    return [f"{ENV_NAMES[name]}={value}" for name, (value, _) in best.items()]


def describe(label: str, result: dict) -> str:
    return (f"{label:<18} correct {result['answer_accuracy']:.2f}  refused "
            f"{result['refusal_rate']:.2f}  retrieval {result['retrieval_rate']:.2f}  "
            f"answer {result['median_total_s']} s  failed {','.join(result['failed']) or '-'}")


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Phase 25B experiments")
    parser.add_argument("group", nargs="?", default="all", choices=["all", *GROUPS])
    parser.add_argument("--model", default=settings.ollama_model)
    args = parser.parse_args(argv)
    client = client or ob.make_client()
    base = {"top_k": settings.rag_top_k, "chunk_size": settings.rag_chunk_size}
    if settings.ollama_num_ctx:
        base["num_ctx"] = settings.ollama_num_ctx
    if settings.ollama_num_thread:
        base["num_thread"] = settings.ollama_num_thread
    wanted = GROUPS if args.group == "all" else {args.group: GROUPS[args.group]}
    variants: list[tuple[str, int, dict]] = []
    try:
        if not ob.is_installed(args.model, ob.installed_models(client)):
            raise ob.BenchError(f"model not installed (ollama pull {args.model})")
        indexes = {base["chunk_size"]: build_index(client, base["chunk_size"])}
        print(f"model {args.model}, baseline {base}")
        baseline = run_variant(client, args.model, base, indexes[base["chunk_size"]])
        print(describe("baseline", baseline), flush=True)
        for items in wanted.values():
            for name, value in items:
                if base.get(name) == value:
                    continue
                values = {**base, name: value}
                size = values["chunk_size"]
                if size not in indexes:
                    indexes[size] = build_index(client, size)
                result = run_variant(client, args.model, values, indexes[size])
                variants.append((name, value, result))
                print(describe(f"{name}={value}", result), flush=True)
    except ob.BenchError as exc:
        print("reason:", exc)
        print("RESULT: FAIL")
        return 1

    lines = recommend(baseline, variants)
    print("\nSuggested .env lines:" if lines else "\nNo setting beat the baseline: change nothing.")
    for line in lines:
        print("  " + line)
    report = ob.save_report("experiments", {
        "model": args.model, "baseline": baseline,
        "variants": [{"name": n, "value": v, **r} for n, v, r in variants],
        "suggested": lines,
    })
    print("report:", report)
    metric_keys = ("answer_accuracy", "refusal_rate", "retrieval_rate",
                   "median_total_s", "median_first_token_s")
    ob.log_to_mlflow("experiments", [
        (label, {"model": args.model, **result["values"]},
         {key: result[key] for key in metric_keys})
        for label, result in [("baseline", baseline)]
        + [(f"{n}={v}", r) for n, v, r in variants]
    ], report)
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())