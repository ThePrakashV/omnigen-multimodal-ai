"""Phase 25A: measure the local models and the document search on THIS computer.

Run from omnigen\\backend with the venv active (close other heavy programs first):
    python -m src.research.benchmark

It only measures: no setting is changed. A JSON report goes to research_reports and
one run per model to MLflow. The last line is RESULT: PASS or RESULT: FAIL.
"""

import argparse
import sys
import tempfile
import time

import httpx
import numpy as np

from src.core.config import get_settings
from src.rag import store
from src.rag.chunker import Chunk
from src.research import ollama_bench as ob

CODE_WORD = "MANGO-4821"
PROMPTS = {
    "short": [{"role": "user", "content": "What is a vector database? Answer in two sentences."}],
    "document": [
        {"role": "system", "content": "Answer using only the context. Be short."},
        {"role": "user", "content": "<context>\n" + ("The office opens at 9 AM on weekdays. "
         "Visitors must sign in at the front desk. ") * 25 + "\n</context>\n\n"
         "Question: When does the office open?"},
    ],
}


def long_chat(turns: int = 40) -> list[dict]:
    """A chat that tells a code word first and asks for it after a lot of other text."""
    filler = "We talked about the weather, the garden and the weekend plans. " * 8
    messages = [{"role": "user", "content": f"Remember this code word: {CODE_WORD}."},
                {"role": "assistant", "content": "Okay, I will remember it."}]
    for number in range(turns):
        messages.append({"role": "user", "content": f"Note {number}: {filler}"})
        messages.append({"role": "assistant", "content": "Noted."})
    messages.append({"role": "user", "content": "What was the code word I told you first?"})
    return messages


def numbered(messages: list[dict], number: int) -> list[dict]:
    """Start every run with different text.

    Ollama keeps the last prompt cached, so repeating the same one would look much
    faster than a real new question.
    """
    first = {**messages[0], "content": f"[run {number}] {messages[0]['content']}"}
    return [first, *messages[1:]]


def context_check(client: httpx.Client, model: str) -> dict:
    """Is old text of a long chat lost with the default context size?"""
    default = ob.timed_chat(client, model, long_chat())
    large = ob.timed_chat(client, model, long_chat(), {"num_ctx": 16384})
    found_default = CODE_WORD in default["answer"].upper()
    found_large = CODE_WORD in large["answer"].upper()
    if found_default:
        result = "OK: the start of a long chat is still seen"
    elif found_large:
        result = "LOST with the default context, found with num_ctx=16384"
    else:
        result = "NOT CONCLUSIVE: the model did not repeat the word in either case"
    return {
        "result": result,
        "default_prompt_tokens": default["prompt_tokens"],
        "large_prompt_tokens": large["prompt_tokens"],
    }


def bench_model(client: httpx.Client, model: str, repeats: int) -> dict:
    ob.unload(client, model)
    cold = ob.timed_chat(client, model, PROMPTS["short"])
    result = {
        "model": model,
        "cold_first_token_s": cold["first_token_s"],
        "load_s": cold["load_s"],
        "memory_mb": ob.loaded_size_mb(client, model),
        "prompts": {},
    }
    for name, messages in PROMPTS.items():
        runs = [ob.timed_chat(client, model, numbered(messages, n)) for n in range(repeats)]
        result["prompts"][name] = {
            key: ob.median_of(runs, key)
            for key in ("first_token_s", "total_s", "tokens_per_s")
        }
        result["prompts"][name]["answer"] = runs[-1]["answer"][:300]
    result["long_chat"] = context_check(client, model)
    return result


def bench_search(chunks_per_document: int = 500, documents: int = 5, repeats: int = 5) -> dict:
    """Time the real FAISS search of the app on made-up vectors in a temporary folder."""
    settings = get_settings()
    real_dir = settings.rag_data_dir
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as folder:
        settings.rag_data_dir = folder
        try:
            chunks = [Chunk(text="x" * 900, page=None) for _ in range(chunks_per_document)]
            for number in range(documents):
                meta = store.create_document(1, f"doc{number}.txt", "txt", 1)
                store.save_index(1, meta["id"], chunks, rng.random((len(chunks), 768)))
                store.update_meta(1, meta["id"], status="ready")
            times = []
            for _ in range(repeats):
                started = time.perf_counter()
                store.search(1, rng.random(768), None, settings.rag_top_k)
                times.append((time.perf_counter() - started) * 1000)
        finally:
            settings.rag_data_dir = real_dir
    return {
        "documents": documents,
        "chunks_total": documents * chunks_per_document,
        "median_ms": round(float(np.median(times)), 1),
    }


def bench_embedding(client: httpx.Client, model: str, repeats: int) -> float | None:
    times = []
    for _ in range(repeats + 1):
        started = time.perf_counter()
        response = client.post("/api/embed", json={"model": model, "input": ["office hours"]})
        if response.status_code != 200:
            return None
        times.append((time.perf_counter() - started) * 1000)
    return round(float(np.median(times[1:])), 1)  # the first call loads the model


def print_model(item: dict) -> None:
    print(f"\n== {item['model']} ==")
    print(f"  cold start: first token {item['cold_first_token_s']} s (load {item['load_s']} s)")
    print(f"  memory used by the model: {item['memory_mb']} MB")
    for name, values in item["prompts"].items():
        print(f"  {name:<9} first token {values['first_token_s']} s, total {values['total_s']} s, "
              f"{values['tokens_per_s']} tokens/s")
    print(f"  long chat: {item['long_chat']['result']}")
    if item["long_chat"]["result"].startswith("LOST"):
        print("  hint: add OLLAMA_NUM_CTX=8192 to .env (uses more memory)")


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Phase 25A benchmark")
    parser.add_argument("--models", nargs="+",
                        default=[settings.ollama_model, settings.ollama_fallback_model])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    client = client or ob.make_client()
    results: list[dict] = []
    try:
        names = ob.installed_models(client)
        for model in args.models:
            if not ob.is_installed(model, names):
                print(f"SKIP {model}: not installed (ollama pull {model})")
                continue
            print(f"measuring {model} ... this takes a few minutes on a CPU", flush=True)
            results.append(bench_model(client, model, max(1, args.repeats)))
            print_model(results[-1])
        if not results:
            raise ob.BenchError("none of the models is installed")
        embed_ms = bench_embedding(client, settings.ollama_embed_model, max(1, args.repeats))
    except ob.BenchError as exc:
        print("reason:", exc)
        print("RESULT: FAIL")
        return 1

    search = bench_search()
    print(f"\nquestion embedding: {embed_ms} ms")
    print(f"document search ({search['chunks_total']} chunks in {search['documents']} documents): "
          f"{search['median_ms']} ms")
    report = ob.save_report("benchmark", {
        "models": results, "embedding_ms": embed_ms, "search": search,
    })
    print("report:", report)
    ob.log_to_mlflow("benchmark", [
        (item["model"], {"model": item["model"]}, {
            "cold_first_token_s": item["cold_first_token_s"],
            "memory_mb": item["memory_mb"],
            **{f"{name}_{key}": values[key] for name, values in item["prompts"].items()
               for key in ("first_token_s", "total_s", "tokens_per_s")},
        })
        for item in results
    ], report)
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())