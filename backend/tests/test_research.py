import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError

from src.core.config import Settings, get_settings
from src.llm.ollama_options import ollama_extras
from src.llm.ollama_provider import OllamaProvider
from src.research import benchmark, experiments, hard_cases
from src.research import ollama_bench as ob
from src.schemas.chat import ChatMessage


def _settings(**values) -> Settings:
    return Settings(_env_file=None, database_url="sqlite://", secret_key="x" * 40, **values)


def _fake_ollama(answer=f"The word is {benchmark.CODE_WORD}.", seen=None):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        if seen is not None:
            seen.append((path, body))
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "tiny:1b"}]})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "tiny:1b", "size": 2**30}]})
        if path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1.0, 0.5]] * len(body["input"])})
        if path == "/api/chat":
            lines = [
                {"message": {"content": answer}},
                {"done": True, "eval_count": 20, "eval_duration": 2_000_000_000,
                 "load_duration": 500_000_000, "prompt_eval_count": 30},
            ]
            return httpx.Response(200, text="\n".join(json.dumps(x) for x in lines))
        return httpx.Response(200, json={})

    return ob.make_client(httpx.MockTransport(handler))


# ---------- settings ----------

def test_nothing_is_sent_by_default():
    assert ollama_extras(_settings()) == {}


def test_set_values_are_sent():
    extras = ollama_extras(
        _settings(ollama_num_ctx=8192, ollama_num_thread=6, ollama_keep_alive="30m")
    )
    assert extras == {"options": {"num_ctx": 8192, "num_thread": 6}, "keep_alive": "30m"}


def test_a_bare_number_of_keep_alive_is_sent_as_a_number():
    assert ollama_extras(_settings(ollama_keep_alive="-1")) == {"keep_alive": -1}


@pytest.mark.parametrize("values", [
    {"ollama_keep_alive": "forever"}, {"ollama_num_ctx": -1}, {"ollama_num_thread": 500},
])
def test_wrong_values_are_refused(values):
    with pytest.raises(ValidationError):
        _settings(**values)


def test_the_chat_provider_sends_the_settings(monkeypatch):
    monkeypatch.setattr(get_settings(), "ollama_num_ctx", 8192)
    monkeypatch.setattr(get_settings(), "ollama_keep_alive", "10m")
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, text=json.dumps({"message": {"content": "ok"}, "done": True}))

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    asyncio.run(provider.complete([ChatMessage(role="user", content="hi")]))
    assert seen[0]["options"] == {"num_ctx": 8192} and seen[0]["keep_alive"] == "10m"


# ---------- measuring ----------

def test_timed_chat_reads_the_ollama_numbers():
    run = ob.timed_chat(_fake_ollama("hello"), "tiny:1b", [{"role": "user", "content": "hi"}])
    assert (run["answer"], run["tokens_per_s"], run["load_s"]) == ("hello", 10.0, 0.5)


def test_ollama_not_running_is_a_clear_error():
    def refuse(request):
        raise httpx.ConnectError("no")

    with pytest.raises(ob.BenchError, match="not running"):
        ob.installed_models(ob.make_client(httpx.MockTransport(refuse)))


def test_long_chat_result_says_when_the_word_is_found():
    result = benchmark.context_check(_fake_ollama(), "tiny:1b")
    assert result["result"].startswith("OK")
    lost = benchmark.context_check(_fake_ollama("I do not know"), "tiny:1b")
    assert lost["result"].startswith("NOT CONCLUSIVE")


def test_repeated_runs_do_not_send_the_same_prompt():
    messages = benchmark.PROMPTS["document"]
    first, second = benchmark.numbered(messages, 0), benchmark.numbered(messages, 1)
    assert first[0]["content"] != second[0]["content"] and first[1:] == messages[1:]


def test_search_timing_leaves_the_real_folder_alone():
    before = get_settings().rag_data_dir
    result = benchmark.bench_search(chunks_per_document=10, documents=2, repeats=2)
    assert result["chunks_total"] == 20 and result["median_ms"] >= 0
    assert get_settings().rag_data_dir == before


def test_benchmark_runs_and_writes_a_report(monkeypatch, tmp_path, capsys):
    save = ob.save_report
    monkeypatch.setattr(ob, "save_report", lambda kind, data: save(kind, data, tmp_path))
    monkeypatch.setattr(ob, "log_to_mlflow", lambda *args: True)
    monkeypatch.setattr(benchmark, "bench_search",
                        lambda: {"documents": 1, "chunks_total": 1, "median_ms": 1.0})
    code = benchmark.main(["--models", "tiny:1b", "missing:1b"], _fake_ollama())
    out = capsys.readouterr().out
    assert code == 0 and "SKIP missing:1b" in out and "RESULT: PASS" in out
    report = json.loads(next(tmp_path.glob("benchmark_*.json")).read_text(encoding="utf-8"))
    assert report["models"][0]["memory_mb"] == 1024.0


def test_benchmark_fails_cleanly_without_models(capsys):
    assert benchmark.main(["--models", "missing:1b"], _fake_ollama()) == 1
    assert "RESULT: FAIL" in capsys.readouterr().out


# ---------- experiments ----------

def _result(correct=1.0, seconds=10.0):
    return {"answer_accuracy": correct, "refusal_rate": 1.0, "retrieval_rate": 1.0,
            "median_total_s": seconds}


def test_only_faster_without_lost_answers_is_suggested():
    baseline = _result()
    assert experiments.is_better(baseline, _result(seconds=8.0))
    assert not experiments.is_better(baseline, _result(seconds=9.5))
    assert not experiments.is_better(baseline, _result(correct=0.9, seconds=2.0))


def test_more_correct_answers_count_when_not_slower():
    assert experiments.is_better(_result(correct=0.8), _result(correct=0.9, seconds=10.5))


def test_one_line_per_setting_with_the_best_value():
    lines = experiments.recommend(_result(), [
        ("num_thread", 4, _result(seconds=8.0)),
        ("num_thread", 6, _result(seconds=7.0)),
        ("top_k", 2, _result(seconds=9.9)),
    ])
    assert lines == ["OLLAMA_NUM_THREAD=6"]


def test_experiments_run_end_to_end(monkeypatch, tmp_path, capsys):
    save = ob.save_report
    monkeypatch.setattr(ob, "save_report", lambda kind, data: save(kind, data, tmp_path))
    monkeypatch.setattr(ob, "log_to_mlflow", lambda *args: True)
    seen = []
    code = experiments.main(["threads", "--model", "tiny:1b"], _fake_ollama(seen=seen))
    assert code == 0 and "RESULT: PASS" in capsys.readouterr().out
    threads = {b["options"].get("num_thread") for p, b in seen if p == "/api/chat"}
    assert threads == {None, 4, 6, 12}


def test_hard_case_ids_are_unique():
    ids = [c["id"] for c in hard_cases.ANSWERABLE + hard_cases.UNANSWERABLE]
    assert len(ids) == len(set(ids))