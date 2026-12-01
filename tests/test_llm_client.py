import json
import sys
import threading
import types

import pytest

from paperclip.llm.client import (
    BackendResponse,
    LiteLLMBackend,
    LLMClient,
    LLMError,
    LLMRequest,
    MissingAPIKeyError,
    TransientLLMError,
    _redact,
    require_api_key,
)

MSGS = [{"role": "user", "content": "hi"}]


class ScriptedBackend:
    """Returns/raises the queued items in order."""

    def __init__(self, *items):
        self.items = list(items)
        self.requests: list[LLMRequest] = []

    def complete(self, request):
        self.requests.append(request)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _client(backend, tmp_path, **kw):
    sleeps: list[float] = []
    ticks = iter(range(0, 1000))
    client = LLMClient(
        backend,
        tmp_path / "calls.jsonl",
        sleep=sleeps.append,
        clock=lambda: float(next(ticks)),
        **kw,
    )
    return client, sleeps


def _log(tmp_path):
    return [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]


def test_complete_returns_text_and_logs_one_line(tmp_path):
    backend = ScriptedBackend(BackendResponse("ok", 11, 5, 0.002))
    client, _ = _client(backend, tmp_path, timeout=7.5)
    out = client.complete("openai/gpt-x", MSGS, temperature=0.0, role="agent", max_tokens=50)
    assert (out.text, out.prompt_tokens, out.completion_tokens, out.cost_usd) == (
        "ok",
        11,
        5,
        0.002,
    )
    assert out.attempts == 1 and out.latency_s == 1.0
    req = backend.requests[0]
    assert (req.timeout, req.max_tokens, req.temperature, req.role) == (7.5, 50, 0.0, "agent")
    (rec,) = _log(tmp_path)
    assert rec["model"] == "openai/gpt-x" and rec["role"] == "agent" and rec["ok"] is True
    assert rec["prompt_tokens"] == 11 and rec["completion_tokens"] == 5
    assert rec["cost_usd"] == 0.002 and rec["latency_s"] == 1.0 and rec["error"] is None


def test_transient_errors_are_retried_with_backoff(tmp_path):
    backend = ScriptedBackend(
        TransientLLMError("429"), TransientLLMError("503"), BackendResponse("ok")
    )
    client, sleeps = _client(backend, tmp_path, max_retries=3, backoff_base=2.0)
    out = client.complete("m", MSGS, temperature=0, role="judge")
    assert out.text == "ok" and out.attempts == 3
    assert sleeps == [2.0, 4.0]
    assert len(_log(tmp_path)) == 1  # one line per complete() call, not per attempt


def test_backoff_is_capped(tmp_path):
    backend = ScriptedBackend(*[TransientLLMError("x")] * 4, BackendResponse("ok"))
    client, sleeps = _client(backend, tmp_path, max_retries=4, backoff_base=10, backoff_max=25)
    client.complete("m", MSGS, temperature=0, role="r")
    assert sleeps == [10, 20, 25, 25]


def test_retries_exhausted_raises_and_logs_failure(tmp_path):
    backend = ScriptedBackend(TransientLLMError("a"), TransientLLMError("b"))
    client, sleeps = _client(backend, tmp_path, max_retries=1)
    with pytest.raises(TransientLLMError, match="b"):
        client.complete("m", MSGS, temperature=0, role="r")
    assert len(sleeps) == 1
    (rec,) = _log(tmp_path)
    assert rec["ok"] is False and rec["attempts"] == 2 and "TransientLLMError: b" in rec["error"]


def test_non_transient_errors_are_not_retried(tmp_path):
    backend = ScriptedBackend(LLMError("bad request"), BackendResponse("never"))
    client, sleeps = _client(backend, tmp_path)
    with pytest.raises(LLMError, match="bad request"):
        client.complete("m", MSGS, temperature=0, role="r")
    assert sleeps == [] and len(backend.items) == 1
    assert _log(tmp_path)[0]["attempts"] == 1


def test_logging_is_optional_and_log_dir_is_created(tmp_path):
    LLMClient(ScriptedBackend(BackendResponse("ok"))).complete("m", MSGS, temperature=0, role="r")
    nested = tmp_path / "a" / "b" / "calls.jsonl"
    client = LLMClient(ScriptedBackend(BackendResponse("x"), BackendResponse("y")), nested)
    client.complete("m", MSGS, temperature=0, role="r")
    client.complete("m", MSGS, temperature=0, role="r")
    assert len(nested.read_text().splitlines()) == 2


def test_missing_api_key_names_the_env_var():
    env = {"OPENAI_API_KEY": "sk-secret"}
    for model, var in [
        ("anthropic/claude-x", "ANTHROPIC_API_KEY"),
        ("gemini/gemini-x", "GEMINI_API_KEY"),
        ("xai/grok-x", "XAI_API_KEY"),
        ("deepseek/deepseek-x", "DEEPSEEK_API_KEY"),
    ]:
        with pytest.raises(MissingAPIKeyError, match=var):
            require_api_key(model, env)
    require_api_key("openai/gpt-x", env)
    require_api_key("ollama/llama", env)  # unknown prefix: not checked
    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        require_api_key("openai/gpt-x", {"OPENAI_API_KEY": ""})


def _fake_litellm(monkeypatch, completion, cost):
    mod = types.ModuleType("litellm")
    for name in ["RateLimitError", "Timeout", "APIConnectionError"]:
        setattr(mod, name, type(name, (Exception,), {}))
    mod.ServiceUnavailableError = type("ServiceUnavailableError", (Exception,), {})
    mod.InternalServerError = type("InternalServerError", (Exception,), {})
    mod.BadGatewayError = type("BadGatewayError", (Exception,), {})
    mod.completion = completion
    mod.completion_cost = cost
    monkeypatch.setitem(sys.modules, "litellm", mod)
    return mod


def _response(content="hello"):
    msg = types.SimpleNamespace(content=content)
    usage = types.SimpleNamespace(prompt_tokens=7, completion_tokens=3)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)


def test_litellm_backend_without_key_fails_before_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)  # importing would raise ImportError
    backend = LiteLLMBackend(environ={})
    req = LLMRequest("anthropic/claude-x", tuple(MSGS), 0.0, "agent")
    with pytest.raises(MissingAPIKeyError, match="ANTHROPIC_API_KEY"):
        backend.complete(req)


def test_litellm_backend_maps_response(monkeypatch):
    seen = {}

    def completion(**kw):
        seen.update(kw)
        return _response()

    _fake_litellm(monkeypatch, completion, lambda completion_response: 0.5)
    backend = LiteLLMBackend(environ={"OPENAI_API_KEY": "k"})
    req = LLMRequest("openai/gpt-x", tuple(MSGS), 0.3, "agent", max_tokens=9, timeout=4.0)
    out = backend.complete(req)
    assert out == BackendResponse("hello", 7, 3, 0.5)
    assert seen["model"] == "openai/gpt-x" and seen["temperature"] == 0.3
    assert seen["num_retries"] == 0 and seen["timeout"] == 4.0 and seen["max_tokens"] == 9
    assert "api_key" not in seen


def test_litellm_backend_unpriced_model_gives_none_cost(monkeypatch):
    def no_price(completion_response):
        raise ValueError("This model isn't mapped yet")

    _fake_litellm(monkeypatch, lambda **kw: _response(None), no_price)
    out = LiteLLMBackend(environ={"XAI_API_KEY": "k"}).complete(
        LLMRequest("xai/grok-x", tuple(MSGS), 0.0, "agent")
    )
    assert out.cost_usd is None and out.text == "" and out.prompt_tokens == 7


def test_litellm_backend_classifies_errors(monkeypatch):
    mod = _fake_litellm(monkeypatch, None, None)
    backend = LiteLLMBackend(environ={"OPENAI_API_KEY": "k"})
    req = LLMRequest("openai/gpt-x", tuple(MSGS), 0.0, "agent")

    def raiser(exc):
        def completion(**kw):
            raise exc

        return completion

    mod.completion = raiser(mod.RateLimitError("slow down"))
    with pytest.raises(TransientLLMError, match="RateLimitError"):
        backend.complete(req)
    mod.completion = raiser(mod.BadGatewayError("upstream 502"))
    with pytest.raises(TransientLLMError, match="BadGatewayError"):
        backend.complete(req)
    mod.completion = raiser(ValueError("bad auth"))
    with pytest.raises(LLMError, match="bad auth") as info:
        backend.complete(req)
    assert not isinstance(info.value, TransientLLMError)


def test_502_bad_gateway_is_retried_like_other_transient_errors(monkeypatch, tmp_path):
    mod = _fake_litellm(monkeypatch, None, lambda completion_response: 0.0)
    calls = []

    def completion(**kw):
        calls.append(kw)
        if len(calls) == 1:
            raise mod.BadGatewayError("502 from upstream")
        return _response("recovered")

    mod.completion = completion
    client, sleeps = _client(LiteLLMBackend(environ={"OPENAI_API_KEY": "k"}), tmp_path)
    out = client.complete("openai/gpt-x", MSGS, temperature=0, role="agent")
    assert out.text == "recovered" and out.attempts == 2 and len(calls) == 2
    assert sleeps == [1.0]


def test_redact_removes_key_values_and_masked_fragments():
    env = {"OPENAI_API_KEY": "sk-realsecret123", "XAI_API_KEY": ""}
    text = "bad key sk-realsecret123 and sk-ab****cd and xai-token9 (task-1 kept)"
    out = _redact(text, env)
    assert "realsecret" not in out and "sk-ab" not in out and "xai-token9" not in out
    assert out.count("[REDACTED]") == 3
    assert "task-1" in out


def test_litellm_error_message_is_redacted(monkeypatch):
    mod = _fake_litellm(monkeypatch, None, None)

    def completion(**kw):
        raise ValueError("invalid key sk-realsecret123 (masked sk-ab****cd)")

    mod.completion = completion
    backend = LiteLLMBackend(environ={"OPENAI_API_KEY": "sk-realsecret123"})
    req = LLMRequest("openai/gpt-x", tuple(MSGS), 0.0, "agent")
    with pytest.raises(LLMError) as info:
        backend.complete(req)
    msg = str(info.value)
    assert "realsecret" not in msg and "sk-ab" not in msg
    assert msg == "ValueError: invalid key [REDACTED] (masked [REDACTED])"


def test_calls_log_error_field_is_redacted(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-realsecret123")
    backend = ScriptedBackend(
        LLMError("auth failed for sk-realsecret123"),
        TransientLLMError("rate limited, key sk-ab****cd"),
        TransientLLMError("again sk-ab****cd"),
    )
    client, _ = _client(backend, tmp_path, max_retries=0)
    with pytest.raises(LLMError):
        client.complete("openai/gpt-x", MSGS, temperature=0, role="agent")
    with pytest.raises(TransientLLMError):
        client.complete("openai/gpt-x", MSGS, temperature=0, role="agent")
    raw = (tmp_path / "calls.jsonl").read_text()
    assert "realsecret" not in raw and "sk-ab" not in raw
    errors = [rec["error"] for rec in _log(tmp_path)]
    assert errors == [
        "LLMError: auth failed for [REDACTED]",
        "TransientLLMError: rate limited, key [REDACTED]",
    ]


@pytest.mark.parametrize(
    "response",
    [
        types.SimpleNamespace(choices=[], usage=None),
        types.SimpleNamespace(choices=None),
        types.SimpleNamespace(choices=[types.SimpleNamespace(message=None)]),
        types.SimpleNamespace(),
        _response(content={"not": "text"}),
    ],
)
def test_malformed_provider_response_is_a_non_transient_llm_error(monkeypatch, tmp_path, response):
    _fake_litellm(monkeypatch, lambda **kw: response, lambda completion_response: 0.0)
    client, sleeps = _client(LiteLLMBackend(environ={"OPENAI_API_KEY": "k"}), tmp_path)
    with pytest.raises(LLMError, match="malformed response") as info:
        client.complete("openai/gpt-x", MSGS, temperature=0, role="agent")
    assert not isinstance(info.value, TransientLLMError)
    assert sleeps == []  # not retried
    (rec,) = _log(tmp_path)
    assert rec["ok"] is False and "malformed response" in rec["error"]


def test_concurrent_appends_from_many_clients_keep_calls_log_valid_jsonl(tmp_path):
    log = tmp_path / "calls.jsonl"
    long_text = "x" * 20_000  # long lines make interleaving likely without a shared lock

    def worker(k):
        client = LLMClient(ScriptedBackend(*[BackendResponse(long_text)] * 50), log)
        for _ in range(50):
            client.complete(f"m{k}", MSGS, temperature=0, role="r" * 50_000)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = log.read_text().splitlines()
    assert len(lines) == 400
    assert all(json.loads(line)["ok"] for line in lines)
