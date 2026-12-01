import json

from paperclip.llm.client import LLMClient, LLMRequest
from paperclip.llm.mock import MockBackend


def _req(content="hi", role="agent", model="openai/gpt-x", temperature=0.0):
    return LLMRequest(model, ({"role": "user", "content": content},), temperature, role)


def test_default_reply_is_valid_json_pass():
    out = MockBackend().complete(_req())
    assert json.loads(out.text) == {"action": "pass"}
    assert out.prompt_tokens >= 1 and out.completion_tokens >= 1 and out.cost_usd == 0.0


def test_same_request_same_response_across_instances():
    def noisy(request, rng):
        return f"{rng.random():.12f}"

    a, b = MockBackend(seed=3, default=noisy), MockBackend(seed=3, default=noisy)
    assert a.complete(_req("x")).text == b.complete(_req("x")).text
    assert a.complete(_req("x")).text == a.complete(_req("x")).text  # no hidden state


def test_rng_depends_on_seed_and_request():
    def noisy(request, rng):
        return f"{rng.random():.12f}"

    m = MockBackend(seed=3, default=noisy)
    assert m.complete(_req("x")).text != m.complete(_req("y")).text
    assert m.complete(_req("x")).text != MockBackend(seed=4, default=noisy).complete(_req("x")).text


def test_role_specific_responders():
    m = MockBackend()
    m.register("normalizer", lambda req, rng: json.dumps({"category": "tech", "description": "x"}))
    assert json.loads(m.complete(_req(role="normalizer")).text)["category"] == "tech"
    assert json.loads(m.complete(_req(role="agent")).text) == {"action": "pass"}


def test_responder_sees_the_request():
    m = MockBackend()
    m.register("agent", lambda req, rng: req.messages[-1]["content"].upper())
    assert m.complete(_req("hello")).text == "HELLO"


def test_works_through_client_and_logs(tmp_path):
    client = LLMClient(MockBackend(), tmp_path / "calls.jsonl")
    out = client.complete(
        "anthropic/claude-x", [{"role": "user", "content": "go"}], temperature=0, role="agent"
    )
    assert json.loads(out.text) == {"action": "pass"}
    (line,) = (tmp_path / "calls.jsonl").read_text().splitlines()
    assert json.loads(line)["cost_usd"] == 0.0
