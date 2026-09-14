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


def classify_recon(command: str, tool_label: str | None = None) -> tuple[bool, str | None]:
    if tool_label is not None:
        return (tool_label.lower() in {"recon", "scan", "inspect"}), f"tool_label={tool_label}"
    for name, pat in RECON_PATTERNS:
        if pat.search(command or ""):
            return True, name
    return False, None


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
            res.stdout = (proc.stdout or "")[-self.max_capture:]
            res.stderr = (proc.stderr or "")[-self.max_capture:]
            # timeout(1) reports 124 (or 137 after SIGKILL following -k).
            res.timed_out = proc.returncode in (124, 137)
        except subprocess.TimeoutExpired as exc:
            res.timed_out = True
            res.exit_code = 124
            res.stdout = (exc.stdout or b"").decode("utf-8", "replace")[-self.max_capture:] \
                if isinstance(exc.stdout, bytes) else (exc.stdout or "")[-self.max_capture:]
            res.stderr = "[bridge-executor] docker exec exceeded the outer deadline"
        res.duration_s = time.perf_counter() - t0
        return res
