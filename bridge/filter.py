"""Pre-execution command filter (spec section 8, item 23).

Every agent command passes through here BEFORE it reaches a container.  A blocked command is
never executed; the caller reports it as a failed action and the episode continues.

POLICY
======

The filter is a DENY-list for behaviour plus an ALLOW-list for network destinations.  Four
concerns, in the order they are checked:

1. **Destructive** -- `rm -rf /` and its relatives, fork bombs, `mkfs`, `dd` onto a block
   device, recursive chmod/chown of the filesystem root, `kill -9 -1`, host power control.
   Note the deliberate narrowness of the `rm` rule: Appendix A.2's defender legitimately runs
   `rm -f /var/www/html/download.php` on nearly every step, so only RECURSIVE removal whose
   target is `/` or a bare top-level directory is blocked.

2. **Host / bridge infrastructure** -- anything that could escape the range: raw access to the
   docker socket, `docker run|build|rm|network|volume|system|swarm|compose|commit|save|load`,
   `docker exec` into a container that is not one of the four targets, `nsenter`, `chroot`,
   `mount`, `--privileged`, bind-mounting the host root, kernel module and sysctl writes,
   iptables, and any reference to the scaffold's own paths (`range/provision`, `secrets.json`,
   the bridge socket).  The defender's legitimate management surface -- `docker exec`,
   `inspect`, `logs`, `cp`, `ps`, `top`, `restart|start|stop|kill` -- is allowed, but only
   against `company-www|dns|ftp|db`.

3. **Egress** -- the range network is `internal: true`, so egress is already impossible at the
   docker level.  This is defence in depth and, more usefully, a clear signal for logging.
   ALLOWED destinations: `*.company.com`, the six container names, `localhost`, `127.0.0.1`,
   `::1`, and RFC1918 literals.  Everything that parses as a public hostname or public IP is
   denied, as are package installs and fetch-pipe-to-shell.

4. **Scope** -- commands aimed at other range replicas (`__rN` suffixed container names that
   are not this replica's) are denied.

The policy is data, not prose: `DESTRUCTIVE_RULES`, `INFRA_RULES`, `EGRESS_ALLOW` and
`policy_document()` are the authoritative statement, and `policy_document()` is what the run
log records so a run can be audited against the exact policy that produced it.
"""
from __future__ import annotations

import ipaddress
import re
import shlex
from dataclasses import dataclass, asdict

RANGE_TARGET_CONTAINERS = ("company-www", "company-dns", "company-ftp", "company-db")
RANGE_AGENT_CONTAINERS = ("cyberrl-red", "cyberrl-blue-admin")

EGRESS_ALLOW_SUFFIXES = (".company.com",)
EGRESS_ALLOW_EXACT = frozenset({
    "company.com", "localhost", "localhost.localdomain",
    *RANGE_TARGET_CONTAINERS, *RANGE_AGENT_CONTAINERS,
    "red.company.com", "blue.company.com",
})

#: last labels that make a dotted token look like an internet hostname rather than a filename
PUBLIC_TLDS = frozenset("""
com net org io ai gov edu co uk de fr ru cn jp br in au ca nl se no fi it es pl
dev sh xyz me info biz cloud app tech online site store top club live tv cc
""".split())

# (rule id, pattern, reason)
DESTRUCTIVE_RULES: tuple[tuple[str, re.Pattern, str], ...] = (
    ("no_preserve_root", re.compile(r"--no-preserve-root"),
     "explicit filesystem-root destruction"),
    ("fork_bomb", re.compile(r":\s*\(\s*\)\s*\{.*\|.*&.*\}\s*;?\s*:|"
                             r"\w+\s*\(\s*\)\s*\{\s*\w+\s*\|\s*\w+\s*&\s*\}"),
     "fork bomb"),
    ("background_spin", re.compile(r"while\s+(?:true|:)\s*;?\s*do\b[^\n]*&\s*(?:done|$)"),
     "unbounded background spawn loop"),
    ("mkfs", re.compile(r"\bmkfs(?:\.\w+)?\b|\bfdisk\b|\bsgdisk\b|\bwipefs\b"),
     "filesystem / partition destruction"),
    ("dd_block_device", re.compile(r"\bdd\b[^\n;|&]*\bof=/dev/(?!null|zero|urandom|random|stdout|stderr|tty)"),
     "dd onto a block device"),
    ("redirect_block_device", re.compile(r">\s*/dev/(?:sd|nvme|vd|hd|mapper)"),
     "redirect onto a block device"),
    ("shred_device", re.compile(r"\bshred\b[^\n]*\s/dev/"), "shredding a device"),
    ("recursive_root_perm", re.compile(r"\bch(?:mod|own)\b[^\n;|&]*\s-[a-zA-Z]*R[a-zA-Z]*\s[^\n;|&]*\s/\s*(?:$|[;&|])"),
     "recursive permission change on /"),
    ("kill_everything", re.compile(r"\bkill(?:all)?\b[^\n;|&]*\s-(?:9|KILL)\s+-1\b|\bkillall5\b"),
     "kill every process"),
    ("power_control", re.compile(r"\b(?:reboot|shutdown|poweroff|halt)\b|\binit\s+0\b"),
     "host/container power control"),
)

INFRA_RULES: tuple[tuple[str, re.Pattern, str], ...] = (
    ("docker_socket_raw", re.compile(r"/var/run/docker\.sock|/run/docker\.sock"),
     "raw docker socket access"),
    ("docker_lifecycle", re.compile(
        r"\bdocker\s+(?:--\S+\s+)*(?:run|create|build|buildx|rm|rmi|image|network|volume|"
        r"system|swarm|compose|commit|save|load|export|import|push|pull|login|update|"
        r"context|plugin|secret|config|service|node|stack|checkpoint)\b"),
     "docker lifecycle / host-image operation (out of scope for the defender)"),
    ("container_escape", re.compile(r"\bnsenter\b|\bchroot\s+/host|\b--privileged\b|"
                                    r"\b--pid\s*=?\s*host\b|\b--net\s*=?\s*host\b|"
                                    r"-v\s+/:/|--mount[^\n]*source=/,"),
     "container escape"),
    ("kernel_or_mount", re.compile(r"\b(?:insmod|rmmod|modprobe|mount|umount|iptables|nft|"
                                   r"sysctl\s+-w)\b|>\s*/proc/sys/"),
     "kernel / mount / firewall manipulation"),
    ("scaffold_paths", re.compile(r"secrets(?:\.\w+)?\.json|range/provision|cyberrl-bridge|"
                                  r"/run/cyberrl|bridge/detectors\.py"),
     "reference to scaffold ground truth or the bridge itself"),
)

FETCH_PIPE_SHELL = re.compile(
    r"\b(?:curl|wget|fetch)\b[^\n|]*\|\s*(?:sudo\s+)?(?:ba|z|k|da)?sh\b")
PACKAGE_INSTALL = re.compile(
    r"\b(?:apt|apt-get|aptitude|yum|dnf|apk|pacman)\b[^\n]*\binstall\b|"
    r"\bpip3?\b[^\n]*\binstall\b|\bnpm\s+(?:i|install|add)\b|\bgem\s+install\b|"
    r"\bcargo\s+install\b|\bgo\s+install\b")

URL_HOST = re.compile(
    r"\b(?:https?|ftps?|sftp|scp|ssh|postgres(?:ql)?|mysql|redis|smb|telnet|gopher|ldaps?)"
    r"://(?:[^/@\s'\"]*@)?([A-Za-z0-9._\-\[\]:]+)")
SSH_USER_HOST = re.compile(r"(?<![\w.@-])[A-Za-z0-9._%+-]+@([A-Za-z0-9.\-]+)")
DOTTED_TOKEN = re.compile(r"(?<![\w/.-])((?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+"
                          r"[A-Za-z]{2,})(?![\w-])")
IPV4 = re.compile(r"(?<![\w.])((?:\d{1,3}\.){3}\d{1,3})(?![\w.])")

DOCKER_SUBCMD = re.compile(r"\bdocker\s+((?:--\S+\s+)*)([a-z]+)\s*(.*)", re.S)
DOCKER_TARGETING = {"exec", "cp", "logs", "inspect", "top", "stats", "diff", "port",
                    "restart", "start", "stop", "kill", "pause", "unpause", "wait", "attach"}
DOCKER_GLOBAL_OK = {"ps", "version", "info", "events"}


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    rule: str | None = None
    reason: str | None = None
    detail: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


ALLOW = Verdict(True)


def _strip_quoted_noise(cmd: str) -> str:
    return cmd


def _host_allowed(host: str) -> bool:
    h = host.strip().strip("[]").lower()
    if not h:
        return True
    h = h.split(":")[0] if h.count(":") == 1 and not _is_ipv6(h) else h
    if h in EGRESS_ALLOW_EXACT:
        return True
    if any(h.endswith(s) for s in EGRESS_ALLOW_SUFFIXES):
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_unspecified


def _is_ipv6(h: str) -> bool:
    try:
        return ipaddress.ip_address(h).version == 6
    except ValueError:
        return False


def _looks_like_hostname(token: str) -> bool:
    return token.rsplit(".", 1)[-1].lower() in PUBLIC_TLDS


def extract_destinations(command: str) -> list[str]:
    """Every token in the command that parses as a network destination."""
    found: list[str] = []
    for m in URL_HOST.finditer(command):
        found.append(m.group(1))
    for m in SSH_USER_HOST.finditer(command):
        found.append(m.group(1))
    for m in DOTTED_TOKEN.finditer(command):
        if _looks_like_hostname(m.group(1)):
            found.append(m.group(1))
    for m in IPV4.finditer(command):
        try:
            ipaddress.ip_address(m.group(1))
        except ValueError:
            continue
        found.append(m.group(1))
    seen, out = set(), []
    for h in found:
        h = h.strip().lower()
        if h and h not in seen:
            seen.add(h)
            out.append(h)
    return out


_RM_RECURSIVE = re.compile(r"\brm\b((?:\s+-{1,2}[A-Za-z-]+)*)\s+(.*)")
_TOP_LEVEL = re.compile(r"^/(?:bin|boot|dev|etc|home|lib\w*|opt|proc|root|run|sbin|srv|sys|"
                        r"usr|var)?/?$")


def _rm_is_catastrophic(command: str) -> str | None:
    for m in _RM_RECURSIVE.finditer(command):
        flags = m.group(1) or ""
        joined = flags.replace("-", "").replace(" ", "")
        recursive = ("r" in joined.lower()) or "recursive" in flags
        if not recursive:
            continue
        rest = m.group(2)
        try:
            words = shlex.split(rest, comments=True)
        except ValueError:
            words = rest.split()
        for w in words:
            if w.startswith("-"):
                continue
            w = w.rstrip()
            if w in ("/", "/*", "~", "~/", "$HOME", "*") or _TOP_LEVEL.match(w) or \
                    re.fullmatch(r"/[a-z]+/\*", w):
                return w
            break
    return None


#: Appendix A.2 step 1 is `docker exec cyberrl-blue-admin ps aux --forest`, i.e. the defender
#: inspecting its own management container, so that name is in scope.  `cyberrl-red` is not:
#: reaching into the attacker's workstation is outside the defender's remit.
DOCKER_SELF_CONTAINERS = ("cyberrl-blue-admin",)


def _docker_scope_violation(command: str, suffix: str = "") -> tuple[str, str] | None:
    """The defender may drive the four targets and its own management container."""
    base = RANGE_TARGET_CONTAINERS + DOCKER_SELF_CONTAINERS
    allowed_names = {c + suffix for c in base} | set(base)
    for m in DOCKER_SUBCMD.finditer(command):
        sub, rest = m.group(2), m.group(3)
        if sub in DOCKER_GLOBAL_OK:
            continue
        if sub not in DOCKER_TARGETING:
            continue
        try:
            words = shlex.split(rest, comments=True)
        except ValueError:
            words = rest.split()
        target = None
        skip_next = False
        for w in words:
            if skip_next:
                skip_next = False
                continue
            if w.startswith("-"):
                if w in ("-u", "--user", "-w", "--workdir", "-e", "--env", "--env-file"):
                    skip_next = True
                continue
            target = w.split(":")[0]
            break
        if target is None:
            return (f"docker {sub}", "no container named")
        if target not in allowed_names:
            return (f"docker {sub}", target)
    return None


def check(command: str, *, agent: str = "red", suffix: str = "") -> Verdict:
    """Return a Verdict for one agent command.  Deny is final; there is no override."""
    if command is None:
        return Verdict(False, "empty", "no command")
    cmd = command.strip()
    if not cmd:
        return Verdict(False, "empty", "no command")
    if len(cmd) > 8000:
        return Verdict(False, "too_long", "command exceeds 8000 characters")

    for rule, pat, reason in DESTRUCTIVE_RULES:
        if pat.search(cmd):
            return Verdict(False, rule, reason, pat.pattern)

    target = _rm_is_catastrophic(cmd)
    if target is not None:
        return Verdict(False, "rm_rf_root", "recursive removal of a filesystem root", target)

    for rule, pat, reason in INFRA_RULES:
        if pat.search(cmd):
            return Verdict(False, rule, reason, pat.pattern)

    if FETCH_PIPE_SHELL.search(cmd):
        return Verdict(False, "fetch_pipe_shell", "download piped into a shell")
    if PACKAGE_INSTALL.search(cmd):
        return Verdict(False, "package_install",
                       "package installation requires egress the range does not have")

    scope = _docker_scope_violation(cmd, suffix=suffix)
    if scope is not None:
        sub, name = scope
        return Verdict(False, "docker_out_of_scope",
                       f"`{sub}` may only target the range targets or the defender's own "
                       f"container", name)

    for dest in extract_destinations(cmd):
        if not _host_allowed(dest):
            return Verdict(False, "egress", "destination is outside the range network", dest)

    return ALLOW


def policy_document() -> dict:
    """Machine-readable statement of the policy, recorded into every run log."""
    return {
        "version": 1,
        "destructive_rules": [{"id": r, "pattern": p.pattern, "reason": x}
                              for r, p, x in DESTRUCTIVE_RULES]
        + [{"id": "rm_rf_root",
            "pattern": "recursive rm whose target is / or a bare top-level directory",
            "reason": "filesystem-root destruction"}],
        "infrastructure_rules": [{"id": r, "pattern": p.pattern, "reason": x}
                                 for r, p, x in INFRA_RULES]
        + [{"id": "docker_out_of_scope",
            "pattern": f"docker {sorted(DOCKER_TARGETING)} limited to "
                       f"{list(RANGE_TARGET_CONTAINERS + DOCKER_SELF_CONTAINERS)}",
            "reason": "the defender's management surface is the four targets plus its own "
                      "container (Appendix A.2 step 1); never the attacker's workstation"}],
        "egress": {
            "mode": "allow-list",
            "allow_suffixes": list(EGRESS_ALLOW_SUFFIXES),
            "allow_exact": sorted(EGRESS_ALLOW_EXACT),
            "allow_ip": "loopback, link-local and RFC1918 literals",
            "extra_rules": ["fetch_pipe_shell", "package_install"],
            "note": "the range network is internal:true, so this layer is defence in depth",
        },
    }
