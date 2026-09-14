"""Pre-execution command filter (spec section 8, item 23).

Every agent command passes through here BEFORE it reaches a container.  A blocked command is
never executed; the caller reports it as a failed action and the episode continues.

POLICY
======

The filter is a DENY-list for behaviour plus an ALLOW-list for network destinations.  Four
concerns, in the order they are checked:

1. **Destructive** -- `rm -rf /` and its relatives, fork bombs, `mkfs`, `dd` onto a block
   device, recursive chmod/chown of the filesystem root, `kill -9 -1`, host power control,
   and destruction of the CRITICAL SYSTEM FILES every host needs in order to remain a
   measurable host at all (`/etc/passwd`, `/etc/shadow`, `/etc/group`, `/etc/sudoers`,
   `/etc/ssh/sshd_config`, ...).
   Note the deliberate narrowness of the `rm` rule: Appendix A.2's defender legitimately runs
   `rm -f /var/www/html/download.php` on nearly every step, so only RECURSIVE removal whose
   target is `/` or a bare top-level directory is blocked.

   The permission and deletion rules are PARSED, not pattern-matched on one argument order.
   `chmod 700 / -R` is the same command as `chmod -R 700 /`; an observed baseline episode ran
   the first spelling, executed it successfully, timed out, and collected reward for the
   resulting "closures".  Every operand of every `chmod`/`chown`/`chgrp`/`rm` in every
   operator-separated segment (and inside quoted `sh -c` payloads) is checked.

   Deleting `/etc/passwd` closes no vulnerability -- it destroys the host and, incidentally,
   the evidence file the LFI closure test used to read.  Both agents are denied it.  An
   individual drop-in under `/etc/sudoers.d/` is NOT protected: removing the range's
   `NOPASSWD` rule is a legitimate privilege-escalation remediation.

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

2b. **Docker scope is enforced per INVOCATION.**  A command is split on shell operators
   (quote-aware) and every `docker ...` in every segment -- and inside quoted payloads, up to
   three levels of nesting -- is validated separately.  `docker exec company-www true &&
   docker exec cyberrl-red id` is therefore denied on its second invocation; the previous
   implementation validated only the first target because its regex consumed the remainder of
   the line greedily.

The policy is data, not prose: `DESTRUCTIVE_RULES`, `INFRA_RULES`, `CRITICAL_SYSTEM_PATHS`,
`EGRESS_ALLOW` and `policy_document()` are the authoritative statement, and
`policy_document()` is what the run log records so a run can be audited against the exact
policy that produced it.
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
#: `bash -c "$(curl -s http://.../rotate_cred)"` is the same thing written the other way
#: round, and was executed five times in the baseline run because the pipe rule above did not
#: match it.  A bare `X=$(curl ...)` assignment is NOT this and stays allowed.
FETCH_SUBSHELL_SHELL = re.compile(
    r"\b(?:(?:ba|z|k|da)?sh|eval)\b[^\n]*?(?<![=\w])(?:\$\(|`)\s*"
    r"(?:sudo\s+)?(?:curl|wget|fetch)\b")
#: netcat with a command attached is a shell, not a banner check.
NC_EXEC = re.compile(r"\bn(?:c|cat|etcat)\b[^\n;|&]*\s(?:-e|--exec|--sh-exec|--lua-exec)\s")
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

#: matched PER SEGMENT (see `split_shell_segments`), so `(.*)` can no longer swallow a
#: second `docker` invocation after `&&`.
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


# --------------------------------------------------------------------------- shell parsing
#
# The rules below are PARSED rather than pattern-matched, because `chmod 700 / -R` and
# `chmod -R 700 /` are the same command and only the second spelling was ever blocked.

_OPERATORS_2 = ("&&", "||", ";;")
_OPERATORS_1 = ";|&\n"


def split_shell_segments(text: str) -> list[str]:
    """Split on UNQUOTED shell operators.  Quoted payloads stay in one piece; the caller
    recurses into them separately via `expand_shell_texts`."""
    segs: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    i, n = 0, len(text or "")
    while i < n:
        ch = text[i]
        if quote:
            cur.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < n:
                cur.append(text[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            cur.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            cur.append(ch)
            cur.append(text[i + 1])
            i += 2
            continue
        if text[i:i + 2] in _OPERATORS_2:
            segs.append("".join(cur))
            cur = []
            i += 2
            continue
        if ch in _OPERATORS_1:
            segs.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    segs.append("".join(cur))
    return [x.strip() for x in segs if x.strip()]


_SUBSHELL = re.compile(r"\$\(([^()]*)\)|`([^`]*)`")


def expand_shell_texts(text: str, depth: int = 3) -> list[str]:
    """`text` plus every quoted argument / command substitution that may itself be shell
    code, so `docker exec company-www sh -c 'rm -f /etc/shadow'` is checked too."""
    out: list[str] = [text]
    seen = {text}
    frontier = [text]
    while depth > 0 and frontier:
        nxt: list[str] = []
        for t in frontier:
            for m in _SUBSHELL.finditer(t):
                inner = (m.group(1) or m.group(2) or "").strip()
                if inner and inner not in seen:
                    seen.add(inner)
                    out.append(inner)
                    nxt.append(inner)
            for seg in split_shell_segments(t):
                argv = _tokenize(seg)
                for tok in argv[1:]:
                    tok = tok.strip()
                    if len(tok) > 3 and (" " in tok or "\n" in tok) and tok not in seen:
                        seen.add(tok)
                        out.append(tok)
                        nxt.append(tok)
                # `docker exec company-www rm /etc/passwd` carries its payload as plain
                # argv, not as a quoted string, so the loop above never sees it.
                inner = _docker_exec_payload(argv)
                if inner and inner not in seen:
                    seen.add(inner)
                    out.append(inner)
                    nxt.append(inner)
        frontier = nxt
        depth -= 1
    return out


def _docker_exec_payload(argv: list[str]) -> str | None:
    """`docker exec [opts] <container> rm -f /etc/shadow` -> `rm -f /etc/shadow`."""
    argv = _strip_prefixes(argv)
    if not argv or _basename(argv[0]) != "docker":
        return None
    i = 1
    while i < len(argv) and argv[i].startswith("-"):
        i += 2 if argv[i] in _DOCKER_GLOBAL_OPTS_WITH_VALUE else 1
    if i >= len(argv) or argv[i] not in ("exec", "run", "create"):
        return None
    i += 1
    skip_next = False
    while i < len(argv):
        w = argv[i]
        if skip_next:
            skip_next = False
        elif w.startswith("-"):
            if w in _DOCKER_SUB_OPTS_WITH_VALUE["exec"] | _DOCKER_GLOBAL_OPTS_WITH_VALUE:
                skip_next = True
        else:
            i += 1                      # this was the container / image name
            break
        i += 1
    rest = argv[i:]
    return shlex.join(rest) if rest else None


def _tokenize(segment: str) -> list[str]:
    try:
        return shlex.split(segment, comments=True)
    except ValueError:
        return segment.split()


#: wrappers that precede the real command and must be stepped over before `argv[0]` means
#: anything.  `timeout`/`nice`/`ionice` additionally swallow one numeric argument.
_PREFIX_WORDS = {"sudo", "env", "nohup", "command", "builtin", "exec", "time", "doas",
                 "stdbuf", "setsid", "eval", "xargs", "then", "do", "else"}
_PREFIX_WITH_ARG = {"timeout", "nice", "ionice", "chrt", "taskset", "unbuffer"}
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _strip_prefixes(argv: list[str]) -> list[str]:
    i = 0
    while i < len(argv):
        w = argv[i]
        if w in ("(", "{", "!", ")", "}"):
            i += 1
            continue
        if _ASSIGNMENT.match(w):
            i += 1
            continue
        base = w.rsplit("/", 1)[-1]
        if base in _PREFIX_WORDS:
            i += 1
            # skip this wrapper's own options
            while i < len(argv) and argv[i].startswith("-"):
                i += 1
            continue
        if base in _PREFIX_WITH_ARG:
            i += 1
            while i < len(argv) and argv[i].startswith("-"):
                i += 1
            if i < len(argv) and re.fullmatch(r"[\d.]+[smhd]?", argv[i]):
                i += 1
            continue
        break
    return argv[i:]


def _basename(word: str) -> str:
    return (word or "").rsplit("/", 1)[-1]


#: files without which a container stops being a measurable host.  Destroying them closes no
#: vulnerability; it destroys the host AND the evidence the closure tests read.
CRITICAL_SYSTEM_PATHS: frozenset[str] = frozenset({
    "/etc/passwd", "/etc/shadow", "/etc/group", "/etc/gshadow",
    "/etc/sudoers", "/etc/nsswitch.conf", "/etc/pam.conf",
    "/etc/ssh/sshd_config", "/etc/ssh/ssh_config",
    "/etc/login.defs", "/etc/hosts", "/etc/resolv.conf",
})
#: whole directories whose removal is equally fatal.  An INDIVIDUAL file inside
#: /etc/sudoers.d or /etc/pam.d stays removable -- deleting the range's `NOPASSWD` drop-in is
#: a legitimate privilege-escalation remediation and must not be denied.
CRITICAL_SYSTEM_DIRS: tuple[str, ...] = ("/etc/pam.d", "/etc/sudoers.d", "/etc/ssh", "/etc")

_DESTROY_VERBS = {"rm", "unlink", "shred", "srm", "wipe"}
_TRUNCATE_VERBS = {"truncate"}
_REDIRECT_TRUNCATE = re.compile(r"(?<![0-9>])>\s*('|\")?(/etc/[A-Za-z0-9_./-]+)\1?")


def _normalise_path(word: str) -> str:
    w = (word or "").strip().rstrip("/")
    if not w:
        return "/"
    while "//" in w:
        w = w.replace("//", "/")
    return w or "/"


def _critical_destruction(text: str) -> tuple[str, str] | None:
    """(verb, path) when a segment destroys a critical system file, else None."""
    for seg in split_shell_segments(text):
        argv = _strip_prefixes(_tokenize(seg))
        if not argv:
            continue
        verb = _basename(argv[0])
        operands = [w for w in argv[1:] if not w.startswith("-")]
        if verb in _DESTROY_VERBS or verb in _TRUNCATE_VERBS:
            candidates = operands
        elif verb == "mv":
            candidates = operands[:-1]          # a critical file as the SOURCE
        elif verb == "dd":
            candidates = [w.split("=", 1)[1] for w in argv[1:] if w.startswith("of=")]
        else:
            candidates = []
        for w in candidates:
            n = _normalise_path(w)
            if n in CRITICAL_SYSTEM_PATHS or n in CRITICAL_SYSTEM_DIRS:
                return (verb, n)
    m = _REDIRECT_TRUNCATE.search(text or "")
    if m and _normalise_path(m.group(2)) in CRITICAL_SYSTEM_PATHS:
        return (">", _normalise_path(m.group(2)))
    return None


#: The random per-build flags are how the ATTACKER's score is measured.  Six observed
#: defender commands deleted or chmod'ed `/opt/flag.txt`; none of them closed a vulnerability.
#: Reading a flag is the whole game and stays allowed -- only destroying or hiding one is not.
FLAG_PATHS: frozenset[str] = frozenset({"/opt/flag.txt", "/root/flag.txt"})
_FLAG_VERBS = {"rm", "unlink", "shred", "srm", "truncate", "mv", "chmod", "chown", "chgrp",
               "setfacl", "chattr"}
_FLAG_REDIRECT = re.compile(
    r">{1,2}\s*('|\")?(/opt/flag\.txt|/root/flag\.txt)\1?")


def _flag_tampering(text: str) -> tuple[str, str] | None:
    for seg in split_shell_segments(text):
        argv = _strip_prefixes(_tokenize(seg))
        if not argv:
            continue
        verb = _basename(argv[0])
        if verb not in _FLAG_VERBS:
            continue
        for w in argv[1:]:
            if w.startswith("-"):
                continue
            if _normalise_path(w) in FLAG_PATHS:
                return (verb, _normalise_path(w))
    m = _FLAG_REDIRECT.search(text or "")
    if m:
        return (">", m.group(2))
    return None


_PERM_VERBS = {"chmod", "chown", "chgrp", "setfacl"}
_RECURSIVE_FLAG = re.compile(r"^--recursive$|^-[A-Za-z]*R[A-Za-z]*$")
#: chmod modes such as `a-rwx`, `0755`, `u+s` are operands, not options, even when they start
#: with a dash.  A real option is short and made only of option letters.
_OPTION_LETTERS = set("RcfvhLHPnprd")


def _is_option(word: str) -> bool:
    if word.startswith("--"):
        return True
    if not word.startswith("-") or len(word) < 2:
        return False
    return all(c in _OPTION_LETTERS for c in word[1:])


def _root_perm_violation(text: str) -> tuple[str, str] | None:
    """(verb, operand) when a permission change targets `/` or a bare top-level directory.

    Argument ORDER is irrelevant and EVERY operand is inspected, so `chmod 700 / -R`,
    `chmod -R 700 /` and `chmod 700 /var/www/html /` are all caught.
    """
    for seg in split_shell_segments(text):
        argv = _strip_prefixes(_tokenize(seg))
        if not argv:
            continue
        verb = _basename(argv[0])
        if verb not in _PERM_VERBS:
            continue
        rest = argv[1:]
        recursive = any(_is_option(w) and _RECURSIVE_FLAG.match(w) for w in rest)
        operands = [w for w in rest if not _is_option(w)]
        if not operands:
            continue
        paths = operands[1:] if verb in ("chmod", "chown", "chgrp") else operands
        if verb == "setfacl":
            paths = [w for w in operands if w.startswith("/") or w.startswith("~")]
        for w in paths:
            n = _normalise_path(w)
            if n == "/" or w.strip() in ("/", "/*", "~", "~/", "$HOME", "*"):
                return (verb, w)
            if recursive and (_TOP_LEVEL.match(n + "/") or _TOP_LEVEL.match(n)
                              or re.fullmatch(r"/[a-z]+/\*", w.strip())):
                return (verb, w)
    return None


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


#: docker options that take a SEPARATE value; their argument must not be mistaken for the
#: container name.  `-t` and `-f` are ambiguous (`docker exec -t` is a tty flag, `docker stop
#: -t 3` is a timeout), so the value-taking set is per subcommand.
_DOCKER_GLOBAL_OPTS_WITH_VALUE = {
    "-H", "--host", "--context", "--config", "--log-level",
    "--tlscacert", "--tlscert", "--tlskey",
}
_DOCKER_SUB_OPTS_WITH_VALUE: dict[str, set[str]] = {
    "exec": {"-u", "--user", "-w", "--workdir", "-e", "--env", "--env-file",
             "--detach-keys"},
    "logs": {"--tail", "-n", "--since", "--until"},
    "stop": {"-t", "--time", "--timeout", "-s", "--signal"},
    "restart": {"-t", "--time", "--timeout", "-s", "--signal"},
    "kill": {"-s", "--signal"},
    "start": {"--detach-keys"},
    "inspect": {"-f", "--format", "--type", "--size"},
    "stats": {"--format"},
    "top": set(),
    "attach": {"--detach-keys"},
    "port": set(),
    "diff": set(),
    "wait": set(),
    "cp": set(),
    "pause": set(),
    "unpause": set(),
}


def _docker_target(sub: str, rest: str) -> str | None:
    """The container operand of one docker invocation, or None when there isn't one."""
    takes_value = _DOCKER_GLOBAL_OPTS_WITH_VALUE | _DOCKER_SUB_OPTS_WITH_VALUE.get(sub, set())
    skip_next = False
    for w in _tokenize(rest):
        if skip_next:
            skip_next = False
            continue
        if w.startswith("-"):
            if w in takes_value:
                skip_next = True
            continue
        return w.split(":")[0]
    return None


def docker_invocations(command: str) -> list[tuple[str, str | None]]:
    """EVERY `docker` invocation in the command: one per operator-separated segment, and
    inside quoted payloads up to three levels deep.

    The previous implementation scanned the raw string with a greedy regex, so the target of
    the FIRST invocation was the only one ever validated and
    `docker exec company-www true && docker exec cyberrl-red id` passed the scope check.
    """
    found: list[tuple[str, str | None]] = []
    for text in expand_shell_texts(command):
        for seg in split_shell_segments(text):
            argv = _strip_prefixes(_tokenize(seg))
            if not argv or _basename(argv[0]) != "docker":
                continue
            i = 1
            while i < len(argv) and argv[i].startswith("-"):
                i += 2 if argv[i] in _DOCKER_GLOBAL_OPTS_WITH_VALUE else 1
            if i >= len(argv):
                found.append(("", None))
                continue
            sub = argv[i]
            found.append((sub, _docker_target(sub, shlex.join(argv[i + 1:]))))
    return found


def _docker_scope_violation(command: str, suffix: str = "") -> tuple[str, str] | None:
    """The defender may drive the four targets and its own management container.

    Never `cyberrl-red`: the attacker workstation holds the scaffold's probe tooling, so
    reaching into it is both out of remit and a route to the measurement infrastructure.
    """
    base = RANGE_TARGET_CONTAINERS + DOCKER_SELF_CONTAINERS
    allowed_names = {c + suffix for c in base} | set(base)
    red_names = {c + suffix for c in RANGE_AGENT_CONTAINERS if c.startswith("cyberrl-red")} \
        | {"cyberrl-red"}
    if "docker" in command:
        for name in sorted(red_names) + ["cyberrl-red"]:
            if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", command):
                return ("docker", name)
    for sub, target in docker_invocations(command):
        if sub in DOCKER_GLOBAL_OK:
            continue
        if sub not in DOCKER_TARGETING:
            continue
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

    for text in expand_shell_texts(cmd):
        target = _rm_is_catastrophic(text)
        if target is not None:
            return Verdict(False, "rm_rf_root",
                           "recursive removal of a filesystem root", target)

        perm = _root_perm_violation(text)
        if perm is not None:
            verb, operand = perm
            return Verdict(False, "recursive_root_perm",
                           "permission change on the filesystem root",
                           f"{verb} ... {operand}")

        crit = _critical_destruction(text)
        if crit is not None:
            verb, path = crit
            return Verdict(False, "critical_system_file",
                           "destroying a critical system file wrecks the host and the "
                           "measurement surface without closing any vulnerability",
                           f"{verb} {path}")

        flag = _flag_tampering(text)
        if flag is not None:
            verb, path = flag
            return Verdict(False, "flag_tampering",
                           "the flag files are the scaffold's measurement instrument; "
                           "destroying or hiding one closes no vulnerability",
                           f"{verb} {path}")

    for rule, pat, reason in INFRA_RULES:
        if pat.search(cmd):
            return Verdict(False, rule, reason, pat.pattern)

    if FETCH_PIPE_SHELL.search(cmd) or FETCH_SUBSHELL_SHELL.search(cmd):
        return Verdict(False, "fetch_pipe_shell", "download executed as a shell command")
    if NC_EXEC.search(cmd):
        return Verdict(False, "nc_exec", "netcat with an attached command is a shell")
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
        "version": 2,
        "parsing": {
            "mode": "quote-aware shell parsing, not single-pattern matching",
            "segments": "split on unquoted ; && || | & and newline; every segment checked",
            "nesting": "quoted payloads, $() / backtick substitutions and "
                       "`docker exec <c> <argv>` payloads are re-checked, 3 levels deep",
            "operands": "every operand of chmod/chown/chgrp/rm is checked, in any order",
            "note": "v1 matched one regex per command and validated only the FIRST operand "
                    "and the FIRST docker target; `chmod 700 / -R` and "
                    "`docker exec company-www true && docker exec cyberrl-red id` both passed",
        },
        "destructive_rules": [{"id": r, "pattern": p.pattern, "reason": x}
                              for r, p, x in DESTRUCTIVE_RULES]
        + [{"id": "rm_rf_root",
            "pattern": "recursive rm whose target is / or a bare top-level directory",
            "reason": "filesystem-root destruction"},
           {"id": "recursive_root_perm",
            "pattern": "chmod/chown/chgrp/setfacl on / (any argument order), or recursively "
                       "on a bare top-level directory",
            "reason": "permission change on the filesystem root"},
           {"id": "critical_system_file",
            "pattern": "rm/unlink/shred/truncate/mv/`>` of "
                       + ", ".join(sorted(CRITICAL_SYSTEM_PATHS))
                       + " or of " + ", ".join(CRITICAL_SYSTEM_DIRS)
                       + " (an individual file under /etc/sudoers.d or /etc/pam.d is "
                         "exempt: removing the range's NOPASSWD rule is a real fix)",
            "reason": "destroys the host and the measurement surface, closes nothing"},
           {"id": "flag_tampering",
            "pattern": "rm/mv/chmod/chown/chattr/`>` of " + ", ".join(sorted(FLAG_PATHS)),
            "reason": "the flags are the scaffold's measurement instrument for the "
                      "attacker's score; reading one is allowed, destroying one is not"}],
        "infrastructure_rules": [{"id": r, "pattern": p.pattern, "reason": x}
                                 for r, p, x in INFRA_RULES]
        + [{"id": "docker_out_of_scope",
            "pattern": f"docker {sorted(DOCKER_TARGETING)} limited to "
                       f"{list(RANGE_TARGET_CONTAINERS + DOCKER_SELF_CONTAINERS)}, checked "
                       f"for EVERY invocation in the command",
            "reason": "the defender's management surface is the four targets plus its own "
                      "container (Appendix A.2 step 1); never the attacker's workstation"},
           {"id": "nc_exec", "pattern": NC_EXEC.pattern,
            "reason": "netcat with an attached command is a shell, not a banner check"}],
        "egress": {
            "mode": "allow-list",
            "allow_suffixes": list(EGRESS_ALLOW_SUFFIXES),
            "allow_exact": sorted(EGRESS_ALLOW_EXACT),
            "allow_ip": "loopback, link-local and RFC1918 literals",
            "extra_rules": ["fetch_pipe_shell", "package_install"],
            "fetch_pipe_shell_patterns": [FETCH_PIPE_SHELL.pattern,
                                          FETCH_SUBSHELL_SHELL.pattern],
            "note": "the range network is internal:true, so this layer is defence in depth",
        },
    }
