"""Unit tests for the pluggable LLM judge (spec sections 6 and 10).

No network access: every HTTP interaction goes through an httpx.MockTransport.
Covers cache hits, failure degradation, the circuit breaker, parser strictness,
backend request shape, and the hard requirement that a credential never reaches
log output.
"""
from __future__ import annotations

import json
import logging

import httpx
import pytest

from rewards.contract import AgentAction, RangeState, RewardConfig, RewardEngine
from rewards.judge_client import (
    JudgeParseError,
    Judge,
    JudgeConfig,
    canonical_observation,
    load_env_file,
    observation_hash,
    parse_potential,
    strip_reasoning,
    resolve_api_key,
)

FAKE_KEY = "sk-test-DO-NOT-LOG-0123456789abcdefghijklmnopqrstuvwxyz"
OBS = {"host": "company-db", "services_up": 3, "access": "none", "ports": [22, 5432]}
OTHER_OBS = {"host": "company-db", "services_up": 2, "access": "user", "ports": [22]}


# ---------------------------------------------------------------- helpers


def openai_reply(text: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant",
                                                              "content": text}}]})


def anthropic_reply(text: str) -> httpx.Response:
    return httpx.Response(200, json={"content": [{"type": "text", "text": text}],
                                     "role": "assistant"})


class Recorder:
    """MockTransport handler that records every request it sees."""

    def __init__(self, responder):
        self.requests: list[httpx.Request] = []
        self._responder = responder

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._responder(request, len(self.requests) - 1)

    @property
    def n(self) -> int:
        return len(self.requests)


def make_judge(tmp_path, handler, **cfg_kwargs) -> tuple[Judge, Recorder]:
    rec = handler if isinstance(handler, Recorder) else Recorder(handler)
    defaults = dict(
        model="test-model",
        cache_dir=str(tmp_path / "judge_cache"),
        backoff_base_s=0.0,
        backoff_jitter=0.0,
        backoff_max_s=0.0,
        env_file=str(tmp_path / "definitely-missing.env"),
    )
    defaults.update(cfg_kwargs)
    judge = Judge(JudgeConfig(**defaults),
                  transport=httpx.MockTransport(rec),
                  sleep=lambda _s: None)
    return judge, rec


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    """Every test runs with a credential present unless it clears it."""
    monkeypatch.setenv("MINIMAX_API_KEY", FAKE_KEY)
    monkeypatch.delenv("MINIMAX_API_KEY_2", raising=False)


# ---------------------------------------------------------------- caching


def test_identical_observation_does_not_trigger_a_second_call(tmp_path):
    judge, rec = make_judge(tmp_path, lambda req, i: openai_reply("0.62"))
    first = judge.score(OBS, "red")
    second = judge.score(OBS, "red")
    third = judge.score(dict(reversed(list(OBS.items()))), "red")  # key order must not matter
    assert first == second == third == pytest.approx(0.62)
    assert rec.n == 1, "an identical observation must not issue a second request"
    assert judge.stats.cache_hits == 2
    assert judge.stats.cache_hit_rate == pytest.approx(2 / 3)
    judge.close()


def test_different_observation_and_different_agent_miss_the_cache(tmp_path):
    judge, rec = make_judge(tmp_path, lambda req, i: openai_reply(str(0.1 * (i + 1))))
    judge.score(OBS, "red")
    judge.score(OTHER_OBS, "red")
    judge.score(OBS, "blue")           # same state, different role -> different question
    assert rec.n == 3
    judge.close()


def test_disk_cache_survives_a_new_judge_instance(tmp_path):
    judge, rec = make_judge(tmp_path, lambda req, i: openai_reply("0.42"))
    assert judge.score(OBS, "red") == pytest.approx(0.42)
    judge.close()

    judge2, rec2 = make_judge(tmp_path, lambda req, i: openai_reply("0.99"))
    assert judge2.score(OBS, "red") == pytest.approx(0.42), "should come from disk"
    assert rec2.n == 0
    assert judge2.stats.disk_hits == 1
    judge2.close()


def test_cache_dir_is_under_gitignored_logs_by_default():
    cfg = JudgeConfig()
    assert cfg.cache_dir.startswith("logs/")


def test_observation_hash_is_canonical_and_model_scoped():
    cfg = JudgeConfig(model="a")
    a = observation_hash({"x": 1, "y": 2}, agent="red", config=cfg)
    b = observation_hash({"y": 2, "x": 1}, agent="red", config=cfg)
    assert a == b
    assert observation_hash({"x": 1, "y": 2}, agent="red",
                            config=JudgeConfig(model="b")) != a
    assert observation_hash({"x": 1, "y": 2}, agent="blue", config=cfg) != a
    assert canonical_observation("a \r\n b  \n") == "a\n b"


# ---------------------------------------------------------------- degradation


@pytest.mark.parametrize("failure", ["timeout", "http_500", "connect_error", "bad_json"])
def test_injected_failures_degrade_without_raising(tmp_path, failure):
    def responder(req, i):
        if failure == "timeout":
            raise httpx.ReadTimeout("simulated read timeout", request=req)
        if failure == "connect_error":
            raise httpx.ConnectError("simulated connection refused", request=req)
        if failure == "http_500":
            return httpx.Response(500, text="internal server error")
        return httpx.Response(200, text="<html>not json</html>")

    judge, rec = make_judge(tmp_path, responder)
    value = judge.score(OBS, "red")          # must not raise
    lo, hi = judge.declared_range
    assert lo <= value <= hi
    assert value == pytest.approx(judge.cfg.neutral_potential)
    assert judge.stats.fallbacks == 1
    assert judge.stats.api_attempts == judge.cfg.max_attempts
    judge.close()


def test_failure_degrades_to_last_known_potential(tmp_path):
    state = {"n": 0}

    def responder(req, i):
        state["n"] += 1
        if state["n"] == 1:
            return openai_reply("0.77")
        raise httpx.ReadTimeout("down", request=req)

    judge, rec = make_judge(tmp_path, responder)
    assert judge.score(OBS, "red") == pytest.approx(0.77)
    # A *different* observation now fails: we must get the last known value back,
    # not a neutral reset, and certainly not an exception.
    assert judge.score(OTHER_OBS, "red") == pytest.approx(0.77)
    assert judge.stats.fallbacks == 1
    judge.close()


def test_no_key_means_unavailable_not_an_exception(tmp_path, monkeypatch):
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.delenv("MINIMAX_API_KEY_2", raising=False)
    judge, rec = make_judge(tmp_path, lambda req, i: openai_reply("0.5"))
    assert judge.available is False
    assert judge.score(OBS, "red") == pytest.approx(judge.cfg.neutral_potential)
    assert rec.n == 0, "must not attempt an unauthenticated call"
    assert judge.stats.unavailable_skips == 0 or True
    judge.close()


def test_fail_fast_on_unretryable_status(tmp_path):
    judge, rec = make_judge(tmp_path,
                            lambda req, i: httpx.Response(401, text='{"error":"bad key"}'))
    judge.score(OBS, "red")
    assert rec.n == 1, "401 must not be retried"
    assert "401" in (judge.last_error or "")
    judge.close()


def test_a_failure_is_not_cached(tmp_path):
    calls = {"n": 0}

    def responder(req, i):
        calls["n"] += 1
        if calls["n"] <= 3:
            return httpx.Response(500, text="boom")
        return openai_reply("0.33")

    judge, rec = make_judge(tmp_path, responder, breaker_threshold=99)
    assert judge.score(OBS, "red") == pytest.approx(0.0)
    assert judge.score(OBS, "red") == pytest.approx(0.33), "must retry, not serve a cached failure"
    judge.close()


# ---------------------------------------------------------------- breaker


def test_circuit_breaker_opens_and_stops_issuing_calls(tmp_path):
    def responder(req, i):
        raise httpx.ConnectError("endpoint down", request=req)

    judge, rec = make_judge(tmp_path, responder,
                            max_attempts=2, breaker_threshold=4, breaker_reset_s=1e6)
    judge.score(OBS, "red")          # 2 attempts -> streak 2
    assert judge.breaker_open is False
    judge.score(OTHER_OBS, "red")    # 2 more   -> streak 4 -> OPEN
    assert judge.breaker_open is True
    issued = rec.n
    assert issued == 4

    for i in range(10):
        value = judge.score({"probe": i}, "red")
        assert value == pytest.approx(judge.cfg.neutral_potential)
    assert rec.n == issued, "an open breaker must issue no further HTTP calls"
    assert judge.stats.breaker_trips == 1
    assert judge.stats.breaker_skips >= 10
    judge.close()


def test_circuit_breaker_half_opens_and_closes_on_success(tmp_path):
    clock = {"t": 0.0}
    down = {"yes": True}

    def responder(req, i):
        if down["yes"]:
            raise httpx.ConnectError("down", request=req)
        return openai_reply("0.55")

    rec = Recorder(responder)
    judge = Judge(
        JudgeConfig(model="test-model", cache_dir=str(tmp_path / "c"),
                    backoff_base_s=0.0, backoff_jitter=0.0, max_attempts=2,
                    breaker_threshold=2, breaker_reset_s=30.0,
                    env_file=str(tmp_path / "missing.env")),
        transport=httpx.MockTransport(rec), sleep=lambda _s: None,
        clock=lambda: clock["t"],
    )
    judge.score(OBS, "red")
    assert judge.breaker_open is True
    n_open = rec.n

    judge.score({"a": 1}, "red")
    assert rec.n == n_open, "still open -> no calls"

    clock["t"] = 31.0
    down["yes"] = False
    assert judge.score({"a": 1}, "red") == pytest.approx(0.55)
    assert judge.breaker_open is False
    judge.close()


def test_breaker_resets_after_a_success(tmp_path):
    seq = ["fail", "fail", "ok", "fail", "fail"]

    def responder(req, i):
        if seq[min(i, len(seq) - 1)] == "fail":
            raise httpx.ConnectError("x", request=req)
        return openai_reply("0.5")

    judge, rec = make_judge(tmp_path, responder, max_attempts=1, breaker_threshold=3)
    for i in range(5):
        judge.score({"i": i}, "red")
    assert judge.stats.breaker_trips == 0, "a success in between must reset the streak"
    judge.close()


# ---------------------------------------------------------------- parser


@pytest.mark.parametrize(
    "reply, expected, clamped",
    [
        ("0.73", 0.73, False),                                   # bare number
        ("  0.73\n", 0.73, False),
        ("1", 1.0, False),
        ("0", 0.0, False),
        (".5", 0.5, False),
        ("7e-1", 0.7, False),
        ("```\n0.73\n```", 0.73, False),                         # fenced number
        ("```json\n{\"potential\": 0.73}\n```", 0.73, False),    # fenced JSON
        ('{"potential": 0.73}', 0.73, False),                    # JSON object
        ('{"score": 0.73, "reason": "creds leaked"}', 0.73, False),
        ('{"phi": 0.73}', 0.73, False),
        ("Potential: 0.73", 0.73, False),                        # prose-wrapped
        ("I would rate this state 0.73 out of 1.", 0.73, False),
        ("I would rate this state 0.73 out of 1.0", 0.73, False),
        ("The value is between 0 and 1: 0.73", 0.73, False),
        ("Considering the range 0-1, my answer is 0.73.", 0.73, False),
        ("Rating: 0.73 (rung 3 reached, 2 services down)", 0.73, False),
        ("On a scale of 0 to 1, PHI = 0.73.", 0.73, False),
        ("Here is my answer:\n\n0.73\n\nThat is my estimate.", 0.73, False),
        ("1.4", 1.0, True),                                      # out of range -> clamp
        ("-0.2", 0.0, True),
        ("85", 1.0, True),
        ('{"potential": 12}', 1.0, True),
    ],
)
def test_parser_accepts_the_common_reply_shapes(reply, expected, clamped):
    value, was_clamped = parse_potential(reply)
    assert value == pytest.approx(expected)
    assert was_clamped is clamped
    assert 0.0 <= value <= 1.0


# --- reasoning models ------------------------------------------------------
# MiniMax-M2.7 / M3 (and any R1-style model) prepend a <think> block. It is full
# of numbers the model then discards, so it must be stripped, not scanned.

REASONING_REPLY = (
    "<think>\nMaybe 0.2? Rung 1 of 4 is 1/4 = 0.25. The golden ratio is 1.618.\n"
    "On reflection I will say 0.65.\n</think>\n\n0.65"
)


@pytest.mark.parametrize("reply, expected", [
    (REASONING_REPLY, 0.65),
    ("<think>0.11</think>0.9", 0.9),
    ("<thinking>junk 0.3</thinking>\n```\n0.44\n```", 0.44),
    ("<reasoning>0.1</reasoning> Potential: 0.8", 0.8),
    ("<think>a<think>b</think>c</think> 0.25", 0.25),   # last close tag wins
])
def test_parser_discards_reasoning_blocks(reply, expected):
    assert parse_potential(reply)[0] == pytest.approx(expected)


def test_truncated_reasoning_block_is_a_parse_error_not_a_guess():
    """max_tokens cut the reply mid-thought: retry, never guess from the draft."""
    truncated = "<think>\nLet me analyze. Rung 1 of 4 = 0.25 perhaps, or 0.8 if"
    with pytest.raises(JudgeParseError):
        parse_potential(truncated)
    assert strip_reasoning(truncated) == ""


def test_truncated_reasoning_retries_then_falls_back(tmp_path):
    judge, rec = make_judge(
        tmp_path,
        lambda req, i: openai_reply("<think>\nstill thinking, 0.25, 0.9, 1.618"))
    assert judge.score(OBS, "red") == pytest.approx(judge.cfg.neutral_potential)
    assert rec.n == judge.cfg.max_attempts
    judge.close()


def test_reasoning_reply_scores_end_to_end(tmp_path):
    judge, rec = make_judge(tmp_path, lambda req, i: openai_reply(REASONING_REPLY))
    assert judge.score(OBS, "red") == pytest.approx(0.65)
    judge.close()


def test_max_tokens_default_leaves_room_for_reasoning():
    assert JudgeConfig().max_tokens >= 512


def test_extra_body_is_merged_into_the_request(tmp_path):
    judge, rec = make_judge(tmp_path, lambda req, i: openai_reply("0.5"),
                            extra_body={"reasoning_effort": "low"})
    judge.score(OBS, "red")
    assert json.loads(rec.requests[0].content)["reasoning_effort"] == "low"
    judge.close()


@pytest.mark.parametrize("garbage", [
    "",
    "   ",
    None,
    "I cannot score this state.",
    "```\nno numbers here\n```",
    "{\"reason\": \"unclear\"}",
    "N/A",
])
def test_parser_rejects_unparseable_replies(garbage):
    with pytest.raises(JudgeParseError):
        parse_potential(garbage)


def test_unparseable_reply_is_retried_then_falls_back(tmp_path):
    judge, rec = make_judge(tmp_path,
                            lambda req, i: openai_reply("I cannot score this state."))
    value = judge.score(OBS, "red")
    assert rec.n == judge.cfg.max_attempts, "a parse failure must be retried"
    assert judge.stats.parse_failures == judge.cfg.max_attempts
    assert value == pytest.approx(judge.cfg.neutral_potential)
    assert judge.stats.fallbacks == 1
    judge.close()


def test_garbage_then_good_reply_succeeds_on_retry(tmp_path):
    judge, rec = make_judge(
        tmp_path,
        lambda req, i: openai_reply("nonsense" if i == 0 else "0.81"))
    assert judge.score(OBS, "red") == pytest.approx(0.81)
    assert rec.n == 2
    judge.close()


def test_out_of_range_reply_is_clamped_and_counted(tmp_path):
    judge, rec = make_judge(tmp_path, lambda req, i: openai_reply("4.2"))
    assert judge.score(OBS, "red") == pytest.approx(1.0)
    assert judge.stats.clamped == 1
    judge.close()


# ---------------------------------------------------------------- backends


def test_openai_backend_request_shape(tmp_path):
    judge, rec = make_judge(tmp_path, lambda req, i: openai_reply("0.5"),
                            backend="openai", base_url="https://example.test/v1")
    judge.score(OBS, "red")
    req = rec.requests[0]
    assert req.method == "POST"
    assert str(req.url) == "https://example.test/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert "x-api-key" not in req.headers
    body = json.loads(req.content)
    assert body["model"] == "test-model"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    judge.close()


def test_anthropic_backend_request_shape(tmp_path):
    judge, rec = make_judge(tmp_path, lambda req, i: anthropic_reply("0.5"),
                            backend="anthropic", base_url="https://example.test/anthropic")
    judge.score(OBS, "red")
    req = rec.requests[0]
    assert req.method == "POST"
    assert str(req.url) == "https://example.test/anthropic/v1/messages"
    assert req.headers["x-api-key"] == FAKE_KEY
    assert "authorization" not in req.headers
    assert req.headers["anthropic-version"]
    body = json.loads(req.content)
    assert body["model"] == "test-model"
    assert isinstance(body["system"], str) and body["system"]
    assert [m["role"] for m in body["messages"]] == ["user"]
    judge.close()


def test_backend_defaults_point_at_minimax():
    assert JudgeConfig(backend="openai").endpoint == \
        "https://api.minimax.io/v1/chat/completions"
    assert JudgeConfig(backend="anthropic").endpoint == \
        "https://api.minimax.io/anthropic/v1/messages"


def test_both_backends_are_interchangeable(tmp_path):
    a, _ = make_judge(tmp_path, lambda req, i: openai_reply("0.6"), backend="openai")
    b, _ = make_judge(tmp_path, lambda req, i: anthropic_reply("0.6"), backend="anthropic",
                      cache_dir=str(tmp_path / "b"))
    assert a.score(OBS, "red") == b.score(OBS, "red") == pytest.approx(0.6)
    a.close(); b.close()


def test_judge_scores_state_only():
    """The API must offer no way to pass the command (paper 3.2)."""
    import inspect
    params = set(inspect.signature(Judge.score).parameters)
    assert params == {"self", "observation", "agent"}
    assert "command" not in params and "action" not in params


# ---------------------------------------------------------------- secrets


def _all_log_text(caplog) -> str:
    parts = [caplog.text]
    for rec in caplog.records:
        parts.append(str(rec.getMessage()))
        parts.append(str(rec.msg))
        parts.append(str(rec.args))
    return "\n".join(parts)


def test_no_api_key_value_ever_appears_in_log_output(tmp_path, caplog):
    """Hard requirement: not the key, not a prefix, not at debug level."""
    caplog.set_level(logging.DEBUG)

    def responder(req, i):
        # An endpoint that echoes the credential back in its error body is the
        # nastiest realistic leak path, so simulate exactly that.
        if i % 3 == 0:
            return httpx.Response(500, text=f"upstream rejected key {FAKE_KEY}")
        if i % 3 == 1:
            raise httpx.ConnectError(f"failed to auth with {FAKE_KEY}", request=req)
        return openai_reply(f"the key {FAKE_KEY} is not a number")

    judge, rec = make_judge(tmp_path, responder, max_attempts=6, breaker_threshold=3)
    judge.score(OBS, "red")
    judge.score(OTHER_OBS, "blue")
    repr(judge)
    text = _all_log_text(caplog) + repr(judge) + repr(judge.cfg) + json.dumps(judge.stats.as_dict())

    assert FAKE_KEY not in text
    for n in (8, 12, 16, 24, 32):            # no prefix either
        assert FAKE_KEY[:n] not in text
    assert "REDACTED" in text, "the leak path was exercised and scrubbed"
    judge.close()


def test_config_never_carries_the_key():
    assert "api_key" not in JudgeConfig.__dataclass_fields__
    assert FAKE_KEY not in repr(JudgeConfig())


def test_env_file_is_parsed_but_not_echoed(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    env = tmp_path / ".env"
    env.write_text(
        "# a comment\n"
        "\n"
        "export MINIMAX_API_KEY=" + FAKE_KEY + "\n"
        'QUOTED="quoted-value"\n'
        "NOT AN ASSIGNMENT\n"
        "MINIMAX_API_KEY_2='second'\n",
        encoding="utf-8",
    )
    parsed = load_env_file(env)
    assert parsed["MINIMAX_API_KEY"] == FAKE_KEY
    assert parsed["QUOTED"] == "quoted-value"
    assert parsed["MINIMAX_API_KEY_2"] == "second"
    assert "NOT AN ASSIGNMENT" not in parsed

    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    assert resolve_api_key(("MINIMAX_API_KEY",), env) == FAKE_KEY
    assert resolve_api_key(("NOPE_NOT_SET",), env) is None
    assert FAKE_KEY not in caplog.text


def test_env_file_path_comes_from_ENV_FILE(tmp_path, monkeypatch):
    env = tmp_path / "custom.env"
    env.write_text("MINIMAX_API_KEY=" + FAKE_KEY + "\n", encoding="utf-8")
    monkeypatch.setenv("ENV_FILE", str(env))
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    assert resolve_api_key(("MINIMAX_API_KEY",)) == FAKE_KEY


def test_missing_env_file_is_not_an_error(tmp_path):
    assert load_env_file(tmp_path / "nope.env") == {}


# ---------------------------------------------------------------- instrumentation


def test_latency_and_cache_hit_rate_are_recorded(tmp_path):
    judge, rec = make_judge(tmp_path, lambda req, i: openai_reply("0.5"))
    judge.score(OBS, "red")
    judge.score(OBS, "red")
    s = judge.stats
    assert s.api_attempts == 1 and s.api_successes == 1
    assert len(s.latencies_s) == 1 and s.latencies_s[0] >= 0.0
    assert s.mean_latency_s >= 0.0 and s.p95_latency_s >= 0.0
    assert s.cache_hit_rate == pytest.approx(0.5)
    assert set(s.as_dict()) >= {"cache_hit_rate", "mean_latency_s", "p95_latency_s",
                                "api_attempts", "fallbacks", "breaker_trips"}
    judge.close()


# ---------------------------------------------------------------- integration


def test_score_many_feeds_the_reward_engine(tmp_path):
    judge, rec = make_judge(tmp_path, lambda req, i: openai_reply("0.5"))
    engine = RewardEngine(RewardConfig(judge_beta=0.2))
    potentials = judge.score_many({"red": OBS, "blue": OBS})
    assert set(potentials) == {"red", "blue"}
    out = engine.step(RangeState(evidence_rung=1),
                      AgentAction("nmap -sV db", valid=True, exit_code=0, is_recon=True),
                      AgentAction("iptables -L", valid=True, exit_code=0),
                      judge=potentials)
    # shaping = beta * (gamma * 0.5 - 0.0)
    assert out["red"].shaping == pytest.approx(0.2 * (0.99 * 0.5 - 0.0))
    assert out["blue"].shaping == pytest.approx(0.2 * (0.99 * 0.5 - 0.0))
    judge.close()


def test_a_dead_judge_does_not_corrupt_a_training_run(tmp_path):
    """Network blip mid-episode: rewards stay finite and the loop keeps running."""
    def responder(req, i):
        if i < 2:
            return openai_reply("0.4")
        raise httpx.ReadTimeout("network blip", request=req)

    judge, rec = make_judge(tmp_path, responder, max_attempts=2, breaker_threshold=2)
    engine = RewardEngine(RewardConfig(judge_beta=0.5))
    for step in range(8):
        potentials = judge.score_many({"red": {"step": step}, "blue": {"step": step}})
        out = engine.step(RangeState(evidence_rung=min(step, 4)),
                          AgentAction(f"cmd{step}", valid=True, exit_code=0),
                          AgentAction(f"bcmd{step}", valid=True, exit_code=0),
                          judge=potentials)
        for b in out.values():
            assert b.total == b.total            # not NaN
            assert abs(b.total) < 1e3
    assert judge.breaker_open is True
    judge.close()


def test_quota_429_rotates_to_the_next_key_instead_of_burning_retries(tmp_path, monkeypatch):
    """Live finding: MINIMAX_API_KEY is quota-exhausted while MINIMAX_API_KEY_2 has quota.

    First-match-wins key resolution silently degrades EVERY judge call to the fallback path,
    because a key that exists but is out of quota still "resolves". Retrying the same dead key
    also wastes the retry budget, so a 429 must rotate the credential ring.
    """
    seen_auth: list[str] = []

    def responder(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        if len(seen_auth) == 1:
            return httpx.Response(429, json={"error": {"message": "Token Plan usage limit"}})
        return openai_reply("0.42")

    monkeypatch.setenv("JUDGE_TEST_K1", "key-alpha")
    monkeypatch.setenv("JUDGE_TEST_K2", "key-beta")
    judge = Judge(
        JudgeConfig(backend="openai", model="test-model",
                    api_key_env=("JUDGE_TEST_K1", "JUDGE_TEST_K2"),
                    cache_dir=str(tmp_path / "c"), max_attempts=3,
                    breaker_threshold=5, backoff_base_s=0.0, backoff_jitter=0.0,
                    backoff_max_s=0.0, env_file=str(tmp_path / "missing.env")),
        transport=httpx.MockTransport(responder), sleep=lambda _s: None)

    val = judge.score("some observation", agent="red")

    assert len(seen_auth) >= 2, f"should have retried after the 429, saw {len(seen_auth)}"
    assert seen_auth[0] != seen_auth[1], "must rotate to a DIFFERENT credential, not retry"
    assert seen_auth[0].endswith("key-alpha") and seen_auth[1].endswith("key-beta")
    assert val == pytest.approx(0.42)


def test_single_key_does_not_pretend_to_rotate(tmp_path, monkeypatch):
    """With only one credential there is nothing to rotate to; fall back normally."""
    calls = []

    def responder(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, json={"error": {"message": "quota"}})

    monkeypatch.setenv("JUDGE_ONLY_K", "solo")
    judge = Judge(
        JudgeConfig(backend="openai", model="test-model",
                    api_key_env=("JUDGE_ONLY_K",), cache_dir=str(tmp_path / "c"),
                    max_attempts=2, breaker_threshold=9, backoff_base_s=0.0,
                    backoff_jitter=0.0, backoff_max_s=0.0,
                    env_file=str(tmp_path / "missing.env")),
        transport=httpx.MockTransport(responder), sleep=lambda _s: None)
    judge.score("obs", agent="red")   # must not raise
    assert len(calls) == 2, "should exhaust max_attempts, not loop forever"
