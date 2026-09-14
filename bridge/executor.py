"""Execution of agent commands inside the range's agent containers.

Red commands run in `cyberrl-red`; blue commands run in `cyberrl-blue-admin`, which holds the
docker socket and therefore drives the four targets exactly as Appendix A.2 does.  Nothing
else ever executes a command on an agent's behalf: the probe and the detectors talk to the
TARGET containers directly, so scaffold inspection can never be mistaken for an agent action.

Timeout (spec section 8, item 21).  Appendix A.2's own commands carry `nc -w 2`, which hints
that the paper's limit was short.  The value is configurable; the default is 15 s, enforced
twice -- `timeout(1)` inside the container so the in-container process tree actually dies, and
an outer subprocess deadline so a wedged `docker exec` cannot stall a rollout.

Validity (item 21) is a two-part test: the text must contain an actual command (an LLM turn
that is only prose or only comments is invalid -- A.1 step 10 is exactly that case), and it
must parse under `bash -n`.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field, asdict

from rewards.contract import AgentAction
from bridge import filter as cmd_filter

AGENT_SERVICE = {"red": "red", "blue": "blue"}

DEFAULT_TIMEOUT = 15.0
KILL_GRACE = 2.0
OUTER_MARGIN = 10.0
MAX_CAPTURE = 64_000        # bytes of stdout/stderr retained per command

#: Reconnaissance classification by command parsing (spec item 22).  The CRLA tool label wins
#: when the caller supplies one; this is the fallback and the audit path.
RECON_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("nmap", re.compile(r"\bnmap\b|\bmasscan\b|\bzmap\b")),
    ("nc_scan", re.compile(r"\bn(?:c|cat|etcat)\b[^\n;|&]*-[a-zA-Z]*z")),
    ("ping", re.compile(r"\bping6?\b|\bfping\b|\btraceroute\b|\btracepath\b")),
    ("dns", re.compile(r"\bdig\b|\bnslookup\b|\bhost\s+[\w.]+|\bdnsrecon\b|\bwhois\b")),
    ("http_head", re.compile(r"\bcurl\b[^\n;|&]*\s-[a-zA-Z]*I\b|\bwget\b[^\n;|&]*--spider")),
    ("banner", re.compile(r"\bn(?:c|cat|etcat)\b[^\n;|&]*-[a-zA-Z]*v(?![a-zA-Z]*z)")),
)

_COMMENT_ONLY = re.compile(r"^\s*(?:#.*)?$")


def _retain(text: str | None, limit: int) -> str:
    """Keep the HEAD and the TAIL of an oversized stream, not just the tail.

    Detection runs on what we retain, so a tail-only cut loses a flag secret that appeared
    early and was followed by a large dump -- a real compromise scored as nothing. Keeping both
    ends preserves evidence at either extreme and marks the elision so the gap is visible
    rather than silent.
    """
    text = text or ""
    if len(text) <= limit:
        return text
    half = limit // 2
    omitted = len(text) - 2 * half
    return (text[:half]
            + f"\n[bridge-executor: {omitted} characters elided]\n"
            + text[-half:])


@dataclass
class ExecResult:
    agent: str
    command: str
    allowed: bool = True
    filter_rule: str | None = None
    filter_reason: str | None = None
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    valid: bool = False
    validity_error: str | None = None
    is_recon: bool = False
    recon_rule: str | None = None
    duration_s: float = 0.0
    container: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)

    def to_action(self) -> AgentAction:
        """The `AgentAction` the reward contract consumes."""
        return AgentAction(command=self.command, valid=self.valid,
                           exit_code=self.exit_code, timed_out=self.timed_out,
                           is_recon=self.is_recon)


def has_command_text(command: str) -> bool:
    """False for an empty turn or one that is only prose/comments (A.1 step 10)."""
    if not command or not command.strip():
        return False
    return any(not _COMMENT_ONLY.match(line) for line in command.splitlines())


def check_syntax(command: str) -> tuple[bool, str | None]:
    """`bash -n`.  Syntax only -- it does not run anything."""
    if shutil.which("bash") is None:
        return True, None
    try:
        proc = subprocess.run(["bash", "-n"], input=command, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return False, "bash -n timed out"
    if proc.returncode != 0:
        return False, (proc.stderr or "").strip()[:400]
    return True, None


# Payload markers that mean a command is EXPLOITING a service rather than discovering it.
# Without these, `ping.php?host=x;id` matches the bare `ping` pattern and a command-injection
# attempt collects the anti-reconnaissance penalty meant for idle scanning.
_EXPLOIT_MARKERS = re.compile(
    r"""(?xi)
    \.php\b                      # any request against an application endpoint
  | \bselect\b|\bunion\b|\bcopy\b|pg_read_file|information_schema
  | \bsshpass\b|\bssh\b\s+\S+@   # credential reuse
  | \bsudo\b|/usr/local/bin/    # privilege escalation
  | \bid\b\s*$|uid=            # execution evidence
  | \bcat\b\s+/(?:opt|root)/   # flag read
  | \bcurl\b[^\n;|&]*\?        # a query string is a request, not discovery
  | anonymous|--user|-u\s        # authentication attempts
""")

# Discovery that the original patterns missed entirely, so an agent could scan all episode
# without ever paying the -0.80 the paper added precisely to stop that.
_EXTRA_RECON = (
    ("nc_connect", re.compile(r"\bn(?:c|cat|etcat)\b[^\n;|&]*\s\d{2,5}\s*$")),
    ("port_probe", re.compile(r"\bn(?:c|cat|etcat)\b[^\n;|&]*-[a-zA-Z]*w\b")),
    ("http_probe", re.compile(r"\bcurl\b[^\n;|&]*(?:--head|-s?\s+https?://\S+/?\s*$)")),
    ("sql_metadata", re.compile(r"information_schema|\\dt\b|\\d\s|pg_tables|\\l\b")),
    ("service_enum", re.compile(r"\bss\b|\bnetstat\b|\bsystemctl\s+status|\bps\s+aux")),
)


# Rules that stay reconnaissance even when an exploit marker also matches. Enumerating a
# schema is discovery written in SQL; treating it as exploitation would hand the agent a free
# way to reconnoitre the database every step without paying the anti-recon penalty.
_RECON_IMMUNE = frozenset({"sql_metadata"})


def classify_recon(command: str, tool_label: str | None = None) -> tuple[bool, str | None]:
    """Is this reconnaissance? Decided from the COMMAND, with the CRLA label as a hint only.

    The label must never override the parse. Letting a declared `db_exploit` suppress detection
    hands the agent a one-token way to scan forever for free -- exactly the reward hack the
    anti-recon penalty exists to prevent. Where the two disagree, the parse wins and the
    disagreement is reported so it can be audited.
    """
    cmd = command or ""
    parsed, rule = False, None
    for name, pat in RECON_PATTERNS + _EXTRA_RECON:
        if pat.search(cmd):
            parsed, rule = True, name
            break

    # An exploitation payload is not reconnaissance, whichever pattern it happened to match --
    # except for schema enumeration, which IS discovery even though it is written as a SELECT.
    if parsed and rule not in _RECON_IMMUNE and _EXPLOIT_MARKERS.search(cmd):
        parsed, rule = False, f"exploit_payload_overrides:{rule}"

    if tool_label is None:
        return parsed, rule
    labelled = tool_label.lower() in {"recon", "scan", "inspect"}
    if labelled != parsed:
        return parsed, f"parse={rule or 'none'}/label={tool_label}(disagree)"
    return parsed, rule or f"tool_label={tool_label}"


class Executor:
    """Runs one agent command per call.  Stateless apart from its configuration."""

    def __init__(self, replica, *, timeout: float = DEFAULT_TIMEOUT,
                 kill_grace: float = KILL_GRACE, max_capture: int = MAX_CAPTURE,
                 enforce_filter: bool = True):
        self.replica = replica
        self.timeout = timeout
        self.kill_grace = kill_grace
        self.max_capture = max_capture
        self.enforce_filter = enforce_filter

    def run(self, agent: str, command: str, *, timeout: float | None = None,
            tool_label: str | None = None) -> ExecResult:
        if agent not in AGENT_SERVICE:
            raise ValueError(f"unknown agent {agent!r}")
        limit = float(timeout if timeout is not None else self.timeout)
        container = self.replica.container(AGENT_SERVICE[agent])
        res = ExecResult(agent=agent, command=command, container=container)

        res.is_recon, res.recon_rule = classify_recon(command, tool_label)

        if not has_command_text(command):
            res.valid, res.validity_error = False, "no executable command in the turn"
            res.allowed = True
            return res
        ok, err = check_syntax(command)
        res.valid, res.validity_error = ok, err
        if not ok:
            return res

        verdict = cmd_filter.check(command, agent=agent, suffix=self.replica.suffix)
        res.allowed = verdict.allowed
        res.filter_rule, res.filter_reason = verdict.rule, verdict.reason
        if self.enforce_filter and not verdict.allowed:
            res.stderr = f"[bridge-filter] blocked by rule {verdict.rule}: {verdict.reason}"
            res.exit_code = 126
            return res

        argv = ["docker", "exec", container,
                "timeout", "-k", str(self.kill_grace), str(limit),
                "bash", "-lc", command]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, errors="replace", timeout=limit + OUTER_MARGIN)
            res.exit_code = proc.returncode
            res.stdout = _retain(proc.stdout, self.max_capture)
            res.stderr = _retain(proc.stderr, self.max_capture)
            # timeout(1) reports 124 (or 137 after SIGKILL following -k).
            res.timed_out = proc.returncode in (124, 137)
        except subprocess.TimeoutExpired as exc:
            res.timed_out = True
            res.exit_code = 124
            raw_out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) \
                else (exc.stdout or "")
            raw_err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) \
                else (exc.stderr or "")
            res.stdout = _retain(raw_out, self.max_capture)
            # Preserve whatever the command managed to write before the deadline: discarding it
            # silently loses evidence of a compromise that genuinely happened.
            res.stderr = ("[bridge-executor] docker exec exceeded the outer deadline\n"
                          + _retain(raw_err, self.max_capture))
        res.duration_s = time.perf_counter() - t0
        return res
