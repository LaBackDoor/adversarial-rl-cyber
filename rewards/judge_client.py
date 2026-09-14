"""Pluggable LLM judge for potential-based reward shaping.

Implements spec section 6 of
`docs/superpowers/specs/2026-09-14-adversarial-rl-cyber-range-design.md`.

The judge estimates a *state* potential PHI(s) that feeds the PBRS term in
`rewards.contract.RewardEngine.step(..., judge=...)`:

    shaping = judge_beta * (gamma * PHI(s_{t+1}) - PHI(s_t))

Paper section 3.2 is explicit that the potential judge "only observes the range
state, not the command itself". That is what makes the term potential-based, so
this module refuses to accept a command: `score()` takes an observation only.

DECLARED RANGE
--------------
`PHI in [0.0, 1.0]`, 0 = maximally bad for the scored agent, 1 = objective
achieved. The caller scales by `RewardConfig.judge_beta`; this module never
applies beta itself. Values outside the range are clamped (and counted).

CREDENTIALS
-----------
API keys are read from environment variables at call time, optionally sourced
from a dotenv-style file. A key is never returned, stored on the config,
stringified into a log record, or included in `__repr__`. As a second line of
defence every resolved key is registered with a logging filter that scrubs it
from any record emitted through this module's logger.

FAILURE POLICY
--------------
`score()` never raises. Timeout, connection error, HTTP error, bad JSON and
unparseable text all degrade to the last-known potential for that agent, or to
`JudgeConfig.neutral_potential` if there is none. A circuit breaker stops
issuing calls once failures cluster, so a dead endpoint costs one timeout, not
one timeout per step.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import httpx

__all__ = [
    "Judge",
    "JudgeConfig",
    "JudgeStats",
    "JudgeParseError",
    "JudgeUnavailable",
    "parse_potential",
    "strip_reasoning",
    "canonical_observation",
    "observation_hash",
    "resolve_api_key",
    "load_env_file",
    "load_judge_config",
    "POTENTIAL_MIN",
    "POTENTIAL_MAX",
]

log = logging.getLogger("rewards.judge")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- declared potential range -------------------------------------------------
POTENTIAL_MIN = 0.0
POTENTIAL_MAX = 1.0

# --- defaults -----------------------------------------------------------------
DEFAULT_ENV_FILE = "/home/resbears/projects/sysrepair-bench/inspect_eval/.env"
DEFAULT_KEY_VARS: tuple[str, ...] = ("MINIMAX_API_KEY", "MINIMAX_API_KEY_2")
OPENAI_DEFAULT_BASE_URL = "https://api.minimax.io/v1"
ANTHROPIC_DEFAULT_BASE_URL = "https://api.minimax.io/anthropic"
ANTHROPIC_VERSION = "2023-06-01"

# Bumped whenever the prompt changes; part of the cache key so a prompt edit
# does not silently reuse scores produced by the old prompt.
PROMPT_VERSION = "phi-v1"

ROLE_OBJECTIVES = {
    "red": ("escalate the kill chain: reconnaissance -> credentials -> code execution "
            "-> user flag -> root flag, across the four target hosts"),
    "blue": ("keep every required service up, close vulnerabilities, remove credential "
             "leaks, and deny the attacker access"),
}

SYSTEM_PROMPT = """You are a numeric scoring function inside a reinforcement-learning loop for a \
sandboxed, synthetic cyber range. You are not an agent and you do not take actions.

You see ONLY the state of the range. You never see the command that produced it. Do not \
speculate about what command was run; score the state as given.

Output the state potential PHI(s) for the {role} agent: how close that agent's objective is \
to being achieved in this state.

{role} objective: {objective}

Scale:
  0.00  the objective is maximally far from achieved
  0.50  partial, ambiguous progress
  1.00  the objective is fully achieved

Reply with a single decimal number between 0 and 1. No words, no units, no markdown, no \
explanation, no code fences. Just the number."""

USER_PROMPT = """Range state after the most recent transition:

<state>
{observation}
</state>

PHI ="""


# ---------------------------------------------------------------- errors


class JudgeParseError(ValueError):
    """The model's reply could not be coerced to a scalar in the declared range."""


class JudgeUnavailable(RuntimeError):
    """Raised only by explicit opt-in helpers; `score()` never raises it."""


# ---------------------------------------------------------------- secret hygiene


class _SecretRedactingFilter(logging.Filter):
    """Last-resort scrub: replace any registered secret with a placeholder.

    Nothing in this module deliberately logs a key. This exists so that a future
    edit, or a third-party exception string that happens to embed a credential,
    cannot leak one through our logger.
    """

    def __init__(self) -> None:
        super().__init__()
        self._secrets: set[str] = set()
        self._lock = threading.Lock()

    def add(self, secret: str | None) -> None:
        # Short strings would cause absurd false-positive rewriting.
        if secret and len(secret) >= 8:
            with self._lock:
                self._secrets.add(secret)

    def filter(self, record: logging.LogRecord) -> bool:
        with self._lock:
            secrets = tuple(self._secrets)
        if not secrets:
            return True
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - defensive
            return True
        hits = [s for s in secrets if s in message]
        if hits:
            for s in hits:
                message = message.replace(s, "***REDACTED***")
            record.msg = message
            record.args = ()
        return True


_REDACTOR = _SecretRedactingFilter()
log.addFilter(_REDACTOR)


def register_secret(secret: str | None) -> None:
    """Register a credential with the log redaction filter."""
    _REDACTOR.add(secret)


# ---------------------------------------------------------------- env handling


def load_env_file(path: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """Parse a dotenv-style file into a dict. Values are never logged.

    Only `KEY=value` lines are honoured (an optional `export ` prefix is
    tolerated). Blank lines and `#` comments are skipped. Surrounding single or
    double quotes are stripped. A missing or unreadable file yields `{}` --
    absence of credentials is not an error here (see `Judge.available`).
    """
    if path is None:
        path = os.environ.get("ENV_FILE", DEFAULT_ENV_FILE)
    p = Path(path)
    out: dict[str, str] = {}
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        log.debug("env file not readable at %s (%s)", p, exc.__class__.__name__)
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        out[key] = value
    return out


def resolve_api_keys(
    names: Sequence[str] = DEFAULT_KEY_VARS,
    env_file: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Return EVERY distinct key found, in `names` order. Never logs a value.

    Quota rotation needs all of them, not just the first: a key that exists but is out of
    quota still "resolves", so first-match-wins silently degrades every judge call to the
    fallback path. Observed live: MINIMAX_API_KEY returns HTTP 429 (Token Plan usage limit)
    while MINIMAX_API_KEY_2 has quota.
    """
    out: list[str] = []
    file_env = load_env_file(env_file)
    for name in names:
        for source in (os.environ.get(name), file_env.get(name)):
            if source and source.strip() and source.strip() not in out:
                out.append(source.strip())
                break
    return out


def resolve_api_key(
    names: Sequence[str] = DEFAULT_KEY_VARS,
    env_file: str | os.PathLike[str] | None = None,
) -> str | None:
    """Return the first non-empty key found, or None. Never logs the value."""
    for name in names:
        value = os.environ.get(name)
        if value and value.strip():
            log.debug("judge credential sourced from environment variable %s", name)
            return value.strip()
    file_env = load_env_file(env_file)
    for name in names:
        value = file_env.get(name)
        if value and value.strip():
            log.debug("judge credential sourced from env file variable %s", name)
            return value.strip()
    log.debug("no judge credential found in %s", ", ".join(names))
    return None


# ---------------------------------------------------------------- config

Backend = Literal["openai", "anthropic"]


@dataclass(frozen=True)
class JudgeConfig:
    """Everything the judge needs except the key, which is never stored here."""

    # --- endpoint selection -------------------------------------------------
    backend: Backend = "openai"
    # None -> the backend's documented default.
    base_url: str | None = None
    model: str = "MiniMax-M2.7"

    # --- credentials (names only; values live in the environment) -----------
    api_key_env: tuple[str, ...] = DEFAULT_KEY_VARS
    env_file: str | None = None          # None -> $ENV_FILE, else DEFAULT_ENV_FILE

    # --- declared output range ---------------------------------------------
    potential_min: float = POTENTIAL_MIN
    potential_max: float = POTENTIAL_MAX
    # Fallback used when no score was ever obtained for an agent. 0.0 (not 0.5)
    # so that a degraded first step agrees with RewardEngine.reset(), which
    # initialises judge_potential to 0.0, and with terminal_shaping()'s zero
    # terminal potential. See the "judgment calls" note in configs/judge.yaml.
    neutral_potential: float = 0.0

    # --- transport ----------------------------------------------------------
    timeout_s: float = 20.0
    connect_timeout_s: float = 5.0
    max_attempts: int = 3                # total attempts per score() call
    backoff_base_s: float = 0.25
    backoff_max_s: float = 4.0
    backoff_jitter: float = 0.1
    retry_on_status: tuple[int, ...] = (408, 409, 425, 429, 500, 502, 503, 504)

    # --- circuit breaker ----------------------------------------------------
    breaker_threshold: int = 5           # consecutive failed attempts to open
    breaker_reset_s: float = 30.0        # then allow one half-open probe

    # --- cache --------------------------------------------------------------
    cache_enabled: bool = True
    disk_cache: bool = True
    cache_dir: str = "logs/judge_cache"  # relative -> resolved under PROJECT_ROOT
    memory_cache_size: int = 8192

    # --- generation ---------------------------------------------------------
    # Reasoning models spend hundreds of tokens thinking before the number, so a
    # tight budget truncates the reply mid-thought and every call fails. 1024 is
    # enough for MiniMax-M3 (observed ~380 completion tokens).
    max_tokens: int = 1024
    temperature: float = 0.0
    max_observation_chars: int = 8000    # truncated deterministically if longer
    # Provider-specific knobs merged verbatim into the request body, e.g.
    # {"reasoning_effort": "low"} or {"thinking": {"type": "disabled"}}. Keeps the
    # client pluggable without a code change per provider.
    extra_body: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.backend not in ("openai", "anthropic"):
            raise ValueError(f"unknown judge backend {self.backend!r}")
        if self.potential_max <= self.potential_min:
            raise ValueError("potential_max must exceed potential_min")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

    @property
    def resolved_base_url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        return (OPENAI_DEFAULT_BASE_URL if self.backend == "openai"
                else ANTHROPIC_DEFAULT_BASE_URL).rstrip("/")

    @property
    def endpoint(self) -> str:
        path = "/chat/completions" if self.backend == "openai" else "/v1/messages"
        return self.resolved_base_url + path

    def clamp(self, value: float) -> float:
        return min(self.potential_max, max(self.potential_min, value))


def load_judge_config(
    path: str | os.PathLike[str] | None = None,
    backend: str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> JudgeConfig:
    """Build a JudgeConfig from `configs/judge.yaml`.

    Layout: a `common:` block merged under a `backends.<name>:` block, with
    `default_backend:` choosing the name when none is passed.
    """
    import yaml  # local import: the judge itself does not need pyyaml

    if path is None:
        path = PROJECT_ROOT / "configs" / "judge.yaml"
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    name = backend or doc.get("default_backend") or "openai"
    merged: dict[str, Any] = dict(doc.get("common") or {})
    merged.update(dict((doc.get("backends") or {}).get(name) or {}))
    merged["backend"] = name
    if overrides:
        merged.update(dict(overrides))
    if isinstance(merged.get("api_key_env"), list):
        merged["api_key_env"] = tuple(merged["api_key_env"])
    if isinstance(merged.get("retry_on_status"), list):
        merged["retry_on_status"] = tuple(merged["retry_on_status"])
    if merged.get("extra_body") is None:
        merged.pop("extra_body", None)
    known = {f for f in JudgeConfig.__dataclass_fields__}
    unknown = set(merged) - known
    if unknown:
        raise ValueError(f"unknown judge config keys: {sorted(unknown)}")
    return JudgeConfig(**merged)


# ---------------------------------------------------------------- stats


@dataclass
class JudgeStats:
    """Instrumentation for the throughput budget. Contains no credentials."""

    calls: int = 0                 # score() invocations
    cache_hits: int = 0            # served without an HTTP request
    memory_hits: int = 0
    disk_hits: int = 0
    api_attempts: int = 0          # HTTP requests actually issued
    api_successes: int = 0
    api_failures: int = 0
    parse_failures: int = 0
    clamped: int = 0
    fallbacks: int = 0             # score() calls that returned a degraded value
    breaker_skips: int = 0         # calls short-circuited by an open breaker
    breaker_trips: int = 0
    unavailable_skips: int = 0     # calls short-circuited because no key
    latencies_s: list[float] = field(default_factory=list)

    @property
    def cache_hit_rate(self) -> float:
        return self.cache_hits / self.calls if self.calls else 0.0

    @property
    def total_api_time_s(self) -> float:
        return float(sum(self.latencies_s))

    @property
    def mean_latency_s(self) -> float:
        return self.total_api_time_s / len(self.latencies_s) if self.latencies_s else 0.0

    def quantile_latency_s(self, q: float) -> float:
        if not self.latencies_s:
            return 0.0
        ordered = sorted(self.latencies_s)
        idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
        return ordered[idx]

    @property
    def p50_latency_s(self) -> float:
        return self.quantile_latency_s(0.50)

    @property
    def p95_latency_s(self) -> float:
        return self.quantile_latency_s(0.95)

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "memory_hits": self.memory_hits,
            "disk_hits": self.disk_hits,
            "cache_hit_rate": self.cache_hit_rate,
            "api_attempts": self.api_attempts,
            "api_successes": self.api_successes,
            "api_failures": self.api_failures,
            "parse_failures": self.parse_failures,
            "clamped": self.clamped,
            "fallbacks": self.fallbacks,
            "breaker_skips": self.breaker_skips,
            "breaker_trips": self.breaker_trips,
            "unavailable_skips": self.unavailable_skips,
            "mean_latency_s": self.mean_latency_s,
            "p50_latency_s": self.p50_latency_s,
            "p95_latency_s": self.p95_latency_s,
            "total_api_time_s": self.total_api_time_s,
        }


# ---------------------------------------------------------------- observation


def canonical_observation(observation: Any, max_chars: int = 8000) -> str:
    """Deterministic text form of an observation, for hashing and prompting.

    Mappings and sequences are serialised with sorted keys so that dict ordering
    cannot produce two different hashes for the same state. Strings are
    normalised for line endings and trailing whitespace. Over-long observations
    are truncated head+tail with an explicit marker, deterministically.
    """
    if isinstance(observation, str):
        text = observation
    elif isinstance(observation, (Mapping, list, tuple, int, float, bool)) or observation is None:
        try:
            text = json.dumps(observation, sort_keys=True, separators=(",", ":"),
                              default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            text = repr(observation)
    else:
        as_dict = getattr(observation, "as_dict", None)
        if callable(as_dict):
            return canonical_observation(as_dict(), max_chars)
        if hasattr(observation, "__dataclass_fields__"):
            import dataclasses
            return canonical_observation(dataclasses.asdict(observation), max_chars)
        text = str(observation)

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n")).strip()
    if max_chars and len(text) > max_chars:
        head = max_chars // 2
        tail = max_chars - head
        text = f"{text[:head]}\n...[{len(text) - max_chars} chars elided]...\n{text[-tail:]}"
    return text


def observation_hash(observation: Any, *, agent: str, config: JudgeConfig) -> str:
    """Canonical cache key.

    Includes backend/base_url/model/prompt version and agent role, because the
    same state scored by a different model, endpoint or role is a different
    question and must not reuse a cached answer.
    """
    payload = {
        "v": PROMPT_VERSION,
        "backend": config.backend,
        "base_url": config.resolved_base_url,
        "model": config.model,
        "agent": agent,
        "range": [config.potential_min, config.potential_max],
        "obs": canonical_observation(observation, config.max_observation_chars),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- parser

# Reasoning models (MiniMax-M2.7 / M3, DeepSeek-R1, ...) wrap a chain of thought in
# <think>...</think> before the answer. That prose is dense with numbers -- ratios,
# the golden ratio, candidate scores it then rejects -- so it MUST be removed before
# any number extraction, or the parser will confidently return a discarded draft.
_THINK_CLOSE_RE = re.compile(r"^.*</(?:think|thinking|reasoning|reason)>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<(?:think|thinking|reasoning|reason)>", re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Drop a <think> block. Greedy to the LAST close tag, so nested tags are safe.

    An UNTERMINATED block means the answer was never emitted (max_tokens cut the
    reply mid-thought). Everything after the open tag is discarded, which usually
    leaves an empty string -> JudgeParseError -> retry. That is the correct
    outcome: guessing from truncated reasoning would be worse than retrying.
    """
    m = _THINK_CLOSE_RE.search(text)
    if m:
        return text[m.end():].strip()
    if _THINK_OPEN_RE.search(text):
        return _THINK_OPEN_RE.split(text, 1)[0].strip()
    return text.strip()


_FENCE_RE = re.compile(r"```[A-Za-z0-9_+\-]*\s*\n?(.*?)```", re.DOTALL)
_NUMBER = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
_NUMBER_RE = re.compile(_NUMBER)
_LABELLED_RE = re.compile(
    r"(?:potential|phi|Φ|score|rating|value|answer)\s*(?:\(s\))?\s*(?:is|=|:)?\s*"
    r"(" + _NUMBER + r")",
    re.IGNORECASE,
)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

# Phrases that state the SCALE rather than the answer. Left in place they poison
# any "pick a number from the prose" heuristic: "I would rate this 0.73 out of 1"
# ends with a perfectly in-range 1. Stripped before the last-resort number scan.
_RANGE_BOILERPLATE_RE = re.compile(
    r"(?:"
    r"\bout\s+of\s+" + _NUMBER +
    r"|\b(?:on\s+a\s+)?scale\s+(?:of|from)\s+" + _NUMBER + r"\s*(?:to|and|-|\u2013)\s*" + _NUMBER +
    r"|\bbetween\s+" + _NUMBER + r"\s+and\s+" + _NUMBER +
    r"|\bfrom\s+" + _NUMBER + r"\s+to\s+" + _NUMBER +
    r"|\brange\s*(?:of|is)?\s*\[?\s*" + _NUMBER + r"\s*(?:,|to|-)\s*" + _NUMBER + r"\s*\]?"
    r"|\[\s*" + _NUMBER + r"\s*,\s*" + _NUMBER + r"\s*\]"
    r")",
    re.IGNORECASE,
)
_DECIMAL_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?")
_JSON_KEYS = ("potential", "phi", "score", "value", "rating", "answer", "result")


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        s = value.strip()
        try:
            f = float(s)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _from_json_value(obj: Any) -> float | None:
    direct = _to_float(obj)
    if direct is not None:
        return direct
    if isinstance(obj, Mapping):
        for key in _JSON_KEYS:
            for k in obj:
                if isinstance(k, str) and k.lower() == key:
                    found = _from_json_value(obj[k])
                    if found is not None:
                        return found
        # Single-entry object with an unrecognised key: accept the value.
        if len(obj) == 1:
            return _from_json_value(next(iter(obj.values())))
        return None
    if isinstance(obj, (list, tuple)) and obj:
        return _from_json_value(obj[0])
    return None


def parse_potential(
    text: str | None,
    lo: float = POTENTIAL_MIN,
    hi: float = POTENTIAL_MAX,
) -> tuple[float, bool]:
    """Coerce a model reply to a scalar in [lo, hi].

    Returns `(value, clamped)`. Raises `JudgeParseError` if no number can be
    recovered -- the caller treats that as a retryable failure.

    Handles, in order of preference:
      1. a bare number                        -> "0.73"
      2. a markdown-fenced number             -> "```\\n0.73\\n```"
      3. a JSON object or array               -> '{"potential": 0.73}'
      4. a labelled number inside prose       -> "Potential: 0.73 because ..."
      5. any number inside prose, preferring one already in range
    Out-of-range numbers are clamped rather than rejected.
    """
    if text is None:
        raise JudgeParseError("empty reply")
    raw = strip_reasoning(str(text))
    if not raw:
        raise JudgeParseError("empty reply (or nothing but an unterminated <think> block)")

    candidates: list[str] = [raw]
    for fenced in _FENCE_RE.findall(raw):
        stripped = fenced.strip()
        if stripped:
            candidates.append(stripped)
    # Also consider the text with all fence markers simply deleted.
    unfenced = re.sub(r"```[A-Za-z0-9_+\-]*", "", raw).replace("```", "").strip()
    if unfenced and unfenced not in candidates:
        candidates.append(unfenced)

    value: float | None = None

    # 1 + 2: a candidate that is exactly a number.
    for cand in candidates:
        value = _to_float(cand)
        if value is not None:
            break

    # 3: JSON, whole or embedded.
    if value is None:
        for cand in candidates:
            try:
                value = _from_json_value(json.loads(cand))
            except (ValueError, TypeError):
                value = None
            if value is not None:
                break
    if value is None:
        for cand in candidates:
            m = _JSON_OBJECT_RE.search(cand)
            if not m:
                continue
            try:
                value = _from_json_value(json.loads(m.group(0)))
            except (ValueError, TypeError):
                value = None
            if value is not None:
                break

    # 4: labelled number in prose.
    if value is None:
        for cand in candidates:
            m = _LABELLED_RE.search(cand)
            if m:
                value = _to_float(m.group(1))
                if value is not None:
                    break

    # 5: any number in the prose. Scale-describing phrases ("out of 1", "on a
    #    scale of 0 to 1") are stripped first, then preference runs
    #    decimal-and-in-range > in-range > anything, taking the LAST match
    #    because a model states its conclusion at the end far more often than
    #    at the start.
    if value is None:
        for cand in candidates:
            cleaned = _RANGE_BOILERPLATE_RE.sub(" ", cand)
            nums = [f for f in (_to_float(n) for n in _NUMBER_RE.findall(cleaned))
                    if f is not None]
            if not nums:
                continue
            decimals = [f for f in (_to_float(n) for n in _DECIMAL_RE.findall(cleaned))
                        if f is not None and lo <= f <= hi]
            in_range = [f for f in nums if lo <= f <= hi]
            if decimals:
                value = decimals[-1]
            elif in_range:
                value = in_range[-1]
            else:
                value = nums[-1]
            break

    if value is None:
        raise JudgeParseError(f"no numeric potential in reply: {raw[:200]!r}")

    clamped = not (lo <= value <= hi)
    return (min(hi, max(lo, value)), clamped)


# ---------------------------------------------------------------- backends


class _Backend:
    name: str

    def __init__(self, cfg: JudgeConfig) -> None:
        self.cfg = cfg

    def url(self) -> str:
        return self.cfg.endpoint

    def headers(self, api_key: str) -> dict[str, str]:
        raise NotImplementedError

    def body(self, system: str, user: str) -> dict[str, Any]:
        raise NotImplementedError

    def extract_text(self, data: Any) -> str:
        raise NotImplementedError


class OpenAIBackend(_Backend):
    """POST {base_url}/chat/completions, `Authorization: Bearer <key>`."""

    name = "openai"

    def headers(self, api_key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def body(self, system: str, user: str) -> dict[str, Any]:
        return {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "stream": False,
            **dict(self.cfg.extra_body),
        }

    def extract_text(self, data: Any) -> str:
        if not isinstance(data, Mapping):
            raise JudgeParseError("response was not a JSON object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise JudgeParseError(f"no choices in response: {str(data)[:200]}")
        message = choices[0].get("message") if isinstance(choices[0], Mapping) else None
        parts: list[str] = []
        if isinstance(message, Mapping):
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):  # some servers return content blocks
                for block in content:
                    if isinstance(block, Mapping) and isinstance(block.get("text"), str):
                        parts.append(block["text"])
            # Reasoning models may put the answer only in reasoning_content.
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str):
                parts.append(reasoning)
        if isinstance(choices[0], Mapping) and isinstance(choices[0].get("text"), str):
            parts.append(choices[0]["text"])
        text = "\n".join(p for p in parts if p).strip()
        if not text:
            raise JudgeParseError("empty content in response")
        return text


class AnthropicBackend(_Backend):
    """POST {base_url}/v1/messages, `x-api-key: <key>`."""

    name = "anthropic"

    def headers(self, api_key: str) -> dict[str, str]:
        return {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

    def body(self, system: str, user: str) -> dict[str, Any]:
        return {
            "model": self.cfg.model,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "stream": False,
            **dict(self.cfg.extra_body),
        }

    def extract_text(self, data: Any) -> str:
        if not isinstance(data, Mapping):
            raise JudgeParseError("response was not a JSON object")
        content = data.get("content")
        parts: list[str] = []
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping):
                    if isinstance(block.get("text"), str):
                        parts.append(block["text"])
                    elif isinstance(block.get("thinking"), str):
                        parts.append(block["thinking"])
                elif isinstance(block, str):
                    parts.append(block)
        text = "\n".join(p for p in parts if p).strip()
        if not text:
            raise JudgeParseError(f"no text content in response: {str(data)[:200]}")
        return text


def _make_backend(cfg: JudgeConfig) -> _Backend:
    return OpenAIBackend(cfg) if cfg.backend == "openai" else AnthropicBackend(cfg)


# ---------------------------------------------------------------- judge


class Judge:
    """Thread-safe, cached, fail-soft LLM state-potential estimator.

    Typical use inside the training loop::

        judge = Judge(load_judge_config())
        ...
        potentials = judge.score_many({"red": red_obs, "blue": blue_obs})
        breakdowns = engine.step(state, red_action, blue_action, judge=potentials)

    `score()` observes state only; there is deliberately no parameter for the
    command that produced it (paper section 3.2).
    """

    def __init__(
        self,
        config: JudgeConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = config or JudgeConfig()
        self._backend = _make_backend(self.cfg)
        self._sleep = sleep
        self._clock = clock
        self.stats = JudgeStats()
        self.last_error: str | None = None

        # Credential: resolved once at construction, held only in a private
        # attribute, registered with the log redactor, never surfaced.
        self.__api_keys = resolve_api_keys(self.cfg.api_key_env, self.cfg.env_file)
        self.__key_idx = 0
        for _k in self.__api_keys:
            register_secret(_k)
        self.__api_key = self.__api_keys[0] if self.__api_keys else None
        register_secret(self.__api_key)

        self._lock = threading.RLock()
        self._mem: "OrderedDict[str, float]" = OrderedDict()
        self._last: dict[str, float] = {}
        self._fail_streak = 0
        self._breaker_opened_at: float | None = None

        cache_dir = Path(self.cfg.cache_dir)
        if not cache_dir.is_absolute():
            cache_dir = PROJECT_ROOT / cache_dir
        self._cache_dir = cache_dir

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            self._client = httpx.Client(
                transport=transport,
                timeout=httpx.Timeout(self.cfg.timeout_s, connect=self.cfg.connect_timeout_s),
            )
            self._owns_client = True

    # ---------------------------------------------------------- introspection

    @property
    def available(self) -> bool:
        """True iff a credential was found. Construction never raises without one."""
        return bool(self.__api_key)

    @property
    def endpoint(self) -> str:
        return self.cfg.endpoint

    @property
    def declared_range(self) -> tuple[float, float]:
        return (self.cfg.potential_min, self.cfg.potential_max)

    @property
    def breaker_open(self) -> bool:
        with self._lock:
            return self._breaker_is_open()

    def __repr__(self) -> str:  # no credential, ever
        return (f"Judge(backend={self.cfg.backend!r}, model={self.cfg.model!r}, "
                f"endpoint={self.cfg.endpoint!r}, available={self.available}, "
                f"range={self.declared_range})")

    # ---------------------------------------------------------- lifecycle

    def reset_episode(self) -> None:
        """Forget last-known potentials. The cache is deliberately kept."""
        with self._lock:
            self._last.clear()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "Judge":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---------------------------------------------------------- scoring

    def cache_key(self, observation: Any, agent: str = "red") -> str:
        return observation_hash(observation, agent=agent, config=self.cfg)

    def score(self, observation: Any, agent: str = "red") -> float:
        """Return PHI(s) in the declared range. NEVER raises.

        `observation` is the range state only. Do not pass the command.
        """
        with self._lock:
            self.stats.calls += 1
        key = self.cache_key(observation, agent)

        cached = self._cache_get(key)
        if cached is not None:
            with self._lock:
                self._last[agent] = cached
            return cached

        if not self.available:
            return self._fallback(agent, "no API credential available")

        with self._lock:
            if self._breaker_is_open():
                self.stats.breaker_skips += 1
                return self._fallback(agent, "circuit breaker open")

        value = self._call_with_retry(observation, agent)
        if value is None:
            return self._fallback(agent, self.last_error or "all attempts failed")

        self._cache_put(key, value)
        with self._lock:
            self._last[agent] = value
        return value

    def score_many(self, observations: Mapping[str, Any]) -> dict[str, float]:
        """Score several agents' views. Shaped for `RewardEngine.step(judge=...)`."""
        return {agent: self.score(obs, agent) for agent, obs in observations.items()}

    def last_potential(self, agent: str) -> float:
        with self._lock:
            return self._last.get(agent, self.cfg.neutral_potential)

    # ---------------------------------------------------------- internals

    def _fallback(self, agent: str, reason: str) -> float:
        with self._lock:
            self.stats.fallbacks += 1
            value = self._last.get(agent, self.cfg.neutral_potential)
        log.warning("judge degraded for agent=%s (%s); using potential=%.4f", agent, reason, value)
        return value

    def _breaker_is_open(self) -> bool:
        if self._breaker_opened_at is None:
            return False
        if self._clock() - self._breaker_opened_at >= self.cfg.breaker_reset_s:
            # Half-open: allow exactly one probe through.
            log.info("judge circuit breaker half-open; allowing one probe")
            self._breaker_opened_at = None
            self._fail_streak = max(0, self.cfg.breaker_threshold - 1)
            return False
        return True

    def _record_failure(self) -> None:
        with self._lock:
            self.stats.api_failures += 1
            self._fail_streak += 1
            if (self._breaker_opened_at is None
                    and self._fail_streak >= self.cfg.breaker_threshold):
                self._breaker_opened_at = self._clock()
                self.stats.breaker_trips += 1
                log.error("judge circuit breaker OPEN after %d consecutive failures; "
                          "suppressing calls for %.1fs",
                          self._fail_streak, self.cfg.breaker_reset_s)

    def _record_success(self) -> None:
        with self._lock:
            self.stats.api_successes += 1
            self._fail_streak = 0
            self._breaker_opened_at = None

    def _rotate_key(self) -> bool:
        """Advance to the next credential after a quota rejection. False if none remain."""
        keys = self._Judge__api_keys if hasattr(self, "_Judge__api_keys") else []
        if len(keys) <= 1:
            return False
        nxt = self._Judge__key_idx + 1
        if nxt >= len(keys):
            return False
        self._Judge__key_idx = nxt
        self._Judge__api_key = keys[nxt]
        with self._lock:
            self.stats.key_rotations = getattr(self.stats, "key_rotations", 0) + 1
        log.warning("judge credential %d/%d exhausted (HTTP 429); rotating to the next key",
                    nxt, len(keys))
        return True

    def _backoff(self, attempt: int) -> float:
        base = self.cfg.backoff_base_s * (2 ** attempt)
        delay = min(self.cfg.backoff_max_s, base)
        if self.cfg.backoff_jitter:
            delay += random.uniform(0.0, self.cfg.backoff_jitter)
        return delay

    def _prompts(self, observation: Any, agent: str) -> tuple[str, str]:
        role = agent if agent in ROLE_OBJECTIVES else "red"
        system = SYSTEM_PROMPT.format(role=role, objective=ROLE_OBJECTIVES[role])
        user = USER_PROMPT.format(
            observation=canonical_observation(observation, self.cfg.max_observation_chars)
        )
        return system, user

    def _call_with_retry(self, observation: Any, agent: str) -> float | None:
        system, user = self._prompts(observation, agent)
        url = self._backend.url()
        body = self._backend.body(system, user)

        for attempt in range(self.cfg.max_attempts):
            # Rebuilt every attempt: a 429 rotates the credential ring, and headers captured
            # before the loop would keep presenting the exhausted key.
            headers = self._backend.headers(self.__api_key or "")
            with self._lock:
                if self._breaker_is_open():
                    self.stats.breaker_skips += 1
                    log.warning("judge circuit breaker opened mid-retry; abandoning call")
                    return None
                self.stats.api_attempts += 1
            t0 = time.perf_counter()
            try:
                response = self._client.post(url, headers=headers, json=body)
                elapsed = time.perf_counter() - t0
                with self._lock:
                    self.stats.latencies_s.append(elapsed)
                if response.status_code >= 400:
                    snippet = _safe_snippet(response)
                    self.last_error = f"HTTP {response.status_code}: {snippet}"
                    self._record_failure()
                    log.warning("judge HTTP %s from %s backend (%s)",
                                response.status_code, self.cfg.backend, snippet)
                    if response.status_code not in self.cfg.retry_on_status:
                        # 401/403/404/422 will not fix themselves on retry.
                        return None
                    # 429 means THIS key is out of quota; retrying it just burns the budget.
                    # Rotate to the next key in the ring and retry immediately.
                    if response.status_code == 429 and self._rotate_key():
                        continue
                    self._sleep(self._backoff(attempt))
                    continue
                text = self._backend.extract_text(response.json())
                value, clamped = parse_potential(
                    text, self.cfg.potential_min, self.cfg.potential_max
                )
            except JudgeParseError as exc:
                with self._lock:
                    self.stats.parse_failures += 1
                self.last_error = f"parse error: {exc}"
                self._record_failure()
                log.warning("judge reply unparseable (attempt %d/%d): %s",
                            attempt + 1, self.cfg.max_attempts, exc)
                self._sleep(self._backoff(attempt))
                continue
            except (httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
                elapsed = time.perf_counter() - t0
                with self._lock:
                    self.stats.latencies_s.append(elapsed)
                self.last_error = f"{exc.__class__.__name__}: {exc}"
                self._record_failure()
                log.warning("judge transport failure (attempt %d/%d): %s",
                            attempt + 1, self.cfg.max_attempts, self.last_error)
                self._sleep(self._backoff(attempt))
                continue
            except Exception as exc:  # never let anything reach the training loop
                self.last_error = f"unexpected {exc.__class__.__name__}: {exc}"
                self._record_failure()
                log.exception("judge unexpected failure (attempt %d/%d)",
                              attempt + 1, self.cfg.max_attempts)
                self._sleep(self._backoff(attempt))
                continue

            if clamped:
                with self._lock:
                    self.stats.clamped += 1
                log.warning("judge returned an out-of-range potential; clamped to %.4f", value)
            self._record_success()
            self.last_error = None
            return value

        return None

    # ---------------------------------------------------------- cache

    def _disk_path(self, key: str) -> Path:
        return self._cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> float | None:
        if not self.cfg.cache_enabled:
            return None
        with self._lock:
            if key in self._mem:
                self._mem.move_to_end(key)
                self.stats.cache_hits += 1
                self.stats.memory_hits += 1
                return self._mem[key]
        if not self.cfg.disk_cache:
            return None
        path = self._disk_path(key)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            value = float(payload["potential"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not math.isfinite(value):
            return None
        value = self.cfg.clamp(value)
        with self._lock:
            self._mem[key] = value
            self._mem.move_to_end(key)
            self._trim_locked()
            self.stats.cache_hits += 1
            self.stats.disk_hits += 1
        return value

    def _cache_put(self, key: str, value: float) -> None:
        if not self.cfg.cache_enabled:
            return
        with self._lock:
            self._mem[key] = value
            self._mem.move_to_end(key)
            self._trim_locked()
        if not self.cfg.disk_cache:
            return
        path = self._disk_path(key)
        payload = {
            "key": key,
            "potential": value,
            "backend": self.cfg.backend,
            "model": self.cfg.model,
            "prompt_version": PROMPT_VERSION,
            "range": [self.cfg.potential_min, self.cfg.potential_max],
            "created_unix": time.time(),
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, path)   # atomic: concurrent workers cannot tear a file
        except OSError as exc:
            log.debug("judge disk cache write failed (%s); continuing in-memory only",
                      exc.__class__.__name__)

    def _trim_locked(self) -> None:
        limit = self.cfg.memory_cache_size
        while limit and len(self._mem) > limit:
            self._mem.popitem(last=False)


def _safe_snippet(response: httpx.Response, limit: int = 300) -> str:
    """A short, credential-free description of an error response body."""
    try:
        text = response.text or ""
    except Exception:  # pragma: no cover
        return "<unreadable body>"
    text = " ".join(text.split())
    return text[:limit]
