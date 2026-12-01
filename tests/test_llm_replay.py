import json

import pytest

from paperclip.llm.client import BackendResponse, LLMClient, LLMError, LLMRequest
from paperclip.llm.replay import CassetteMissError, RecordingBackend, ReplayBackend


class Counter:
    """Fake 'real' backend: answers differently on every call."""

    def __init__(self):
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        return BackendResponse(f"reply-{self.calls}", 5, 2, 0.01 * self.calls)


def _req(content="hi", role="agent", temperature=0.0):
    return LLMRequest("openai/gpt-x", ({"role": "user", "content": content},), temperature, role)


def test_record_then_replay_round_trip(tmp_path):
    path = tmp_path / "sub" / "cassette.json"
    rec = RecordingBackend(Counter(), path)
    first, second = rec.complete(_req("a")), rec.complete(_req("b"))

    replay = ReplayBackend(path)
    assert replay.complete(_req("b")) == second  # order-independent across keys
    assert replay.complete(_req("a")) == first
    assert first.cost_usd == pytest.approx(0.01) and second.text == "reply-2"


def test_repeated_identical_requests_replay_in_order_then_exhaust(tmp_path):
    path = tmp_path / "c.json"
    rec = RecordingBackend(Counter(), path)
    rec.complete(_req("a"))
    rec.complete(_req("a"))
    replay = ReplayBackend(path)
    assert [replay.complete(_req("a")).text for _ in range(2)] == ["reply-1", "reply-2"]
    with pytest.raises(CassetteMissError, match="already replayed 2"):
        replay.complete(_req("a"))


def test_unrecorded_request_fails_loudly_and_is_an_llm_error(tmp_path):
    path = tmp_path / "c.json"
    RecordingBackend(Counter(), path).complete(_req("a"))
    with pytest.raises(LLMError, match="No recorded response"):
        ReplayBackend(path).complete(_req("different prompt"))


def test_key_ignores_role_but_not_temperature(tmp_path):
    path = tmp_path / "c.json"
    RecordingBackend(Counter(), path).complete(_req("a", role="agent"))
    replay = ReplayBackend(path)
    assert replay.complete(_req("a", role="relabelled")).text == "reply-1"
    with pytest.raises(CassetteMissError):
        replay.complete(_req("a", temperature=0.7))


def test_cassette_file_is_readable_json(tmp_path):
    path = tmp_path / "c.json"
    RecordingBackend(Counter(), path).complete(_req("a"))
    doc = json.loads(path.read_text())
    assert doc["version"] == 1 and doc["entries"][0]["request"]["messages"][0]["content"] == "a"


def test_unknown_cassette_version_rejected(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"version": 99, "entries": []}))
    with pytest.raises(ValueError, match="version"):
        ReplayBackend(path)


def test_client_over_recording_and_replay(tmp_path):
    cassette = tmp_path / "c.json"
    msgs = [{"role": "user", "content": "go"}]
    live = LLMClient(RecordingBackend(Counter(), cassette))
    recorded = live.complete("openai/gpt-x", msgs, temperature=0, role="agent")

    log = tmp_path / "calls.jsonl"
    replayed = LLMClient(ReplayBackend(cassette), log).complete(
        "openai/gpt-x", msgs, temperature=0, role="judge"
    )
    assert replayed.text == recorded.text and replayed.cost_usd == recorded.cost_usd
    assert json.loads(log.read_text())["role"] == "judge"
