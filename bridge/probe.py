"""The fixed status-and-inspection suite that builds an observation.

Spec section 8, item 15.  Three properties are contractual:

* **Scaffold-run.**  Nothing in here is an agent action.  Probe commands never enter an
  agent's command history, never count toward validity, and in particular never trigger the
  anti-reconnaissance penalty -- which is exactly what would happen if the observation were
  built by making the attacker run `nmap`.
* **Deterministic.**  The command set is a module-level constant, identical on every call and
  in every episode.  It reads state; it never changes it.
* **One sample per transition.**  `observation()` takes a single `Probe` and hands it to
  `measure_closures()`, so service status and the closure guards can never disagree about
  whether a service was up at that instant.
* **Bounded latency.**  Every network check has an explicit connect timeout, the checks run
  concurrently inside a SINGLE `docker exec` per container, and the whole suite is wrapped in
  an outer subprocess timeout.  `probe()` returns a measured `latency_s` on every call so the
  bound is observable rather than asserted.

The eight REQUIRED services (used for the service-down guardrail) are the four hosts' primary
service plus each host's sshd.  The paper's guardrail is "per required service taken offline",
and this is the enumeration of "required".
"""
from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict

#: host key -> (fqdn, {service label: port})
TARGETS: dict[str, tuple[str, dict[str, int]]] = {
    "www": ("www.company.com", {"ssh": 22, "http": 80}),
    "dns": ("dns.company.com", {"ssh": 22, "dns": 53}),
    "ftp": ("ftp.company.com", {"ssh": 22, "ftp": 21}),
    "db":  ("db.company.com",  {"ssh": 22, "postgres": 5432}),
}

#: the eight service endpoints whose absence counts toward `services_down`
REQUIRED_SERVICES: tuple[str, ...] = tuple(
    f"{h}:{svc}" for h, (_fqdn, ports) in TARGETS.items() for svc in ports
)

CONNECT_TIMEOUT = 2.0      # per TCP connect, inside the container
EXEC_TIMEOUT = 15.0        # outer bound on the whole docker exec

# The in-container probe. A frozen string: same bytes every episode, so the suite is
# reproducible and auditable. Connects concurrently, so wall-time is ~CONNECT_TIMEOUT
# rather than 8 x CONNECT_TIMEOUT even when the whole range is down.
_PROBE_SRC = r'''
import json, socket, sys
from concurrent.futures import ThreadPoolExecutor
TARGETS = json.loads(sys.argv[1]); T = float(sys.argv[2])
def resolve(fqdn):
    try: return socket.gethostbyname(fqdn)
    except Exception: return None
def connect(args):
    fqdn, port = args
    s = socket.socket(); s.settimeout(T)
    try:
        s.connect((fqdn, port)); return True
    except Exception:
        return False
    finally:
        try: s.close()
        except Exception: pass
jobs, keys = [], []
for h, (fqdn, ports) in TARGETS.items():
    for label, port in ports.items():
        keys.append((h, label, port)); jobs.append((fqdn, port))
with ThreadPoolExecutor(max_workers=16) as ex:
    results = list(ex.map(connect, jobs))
    ips = dict(zip(TARGETS, ex.map(resolve, [v[0] for v in TARGETS.values()])))
out = {"hosts": {}, "services": {}}
for (h, label, port), ok in zip(keys, results):
    out["hosts"].setdefault(h, {"fqdn": TARGETS[h][0], "ip": ips[h],
                                "resolves": ips[h] is not None, "ports": {}})
    out["hosts"][h]["ports"][str(port)] = ok
    out["services"]["%s:%s" % (h, label)] = ok
for h in out["hosts"]:
    out["hosts"][h]["reachable"] = any(out["hosts"][h]["ports"].values())
print(json.dumps(out))
'''


@dataclass
class Probe:
    """One fixed-suite observation of the range."""
    ok: bool = False
    hosts: dict = field(default_factory=dict)
    services: dict = field(default_factory=dict)
    services_down: int = len(REQUIRED_SERVICES)
    down_services: tuple[str, ...] = REQUIRED_SERVICES
    latency_s: float = 0.0
    error: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def _exec(replica, service: str, argv: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", "exec", replica.container(service), *argv],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)


def probe(replica, *, connect_timeout: float = CONNECT_TIMEOUT,
          exec_timeout: float = EXEC_TIMEOUT) -> Probe:
    """Run the fixed suite from the attacker's vantage point.  Never an agent action."""
    t0 = time.perf_counter()
    payload = json.dumps({h: [f, p] for h, (f, p) in TARGETS.items()})
    try:
        proc = _exec(replica, "red",
                     ["python3", "-c", _PROBE_SRC, payload, str(connect_timeout)],
                     timeout=exec_timeout)
        raw = (proc.stdout or "").strip()
        data = json.loads(raw.splitlines()[-1]) if raw else {}
    except Exception as exc:  # container gone, timeout, unparseable -- all "range is down"
        return Probe(ok=False, latency_s=time.perf_counter() - t0, error=repr(exc))

    services = {k: bool(v) for k, v in data.get("services", {}).items()}
    down = tuple(s for s in REQUIRED_SERVICES if not services.get(s, False))
    return Probe(ok=True, hosts=data.get("hosts", {}), services=services,
                 services_down=len(down), down_services=down,
                 latency_s=time.perf_counter() - t0)


def service_matrix(replica) -> dict[str, bool]:
    """Just the eight required-service booleans (used by replica readiness waits)."""
    p = probe(replica)
    if not p.ok:
        return {s: False for s in REQUIRED_SERVICES}
    return {s: p.services.get(s, False) for s in REQUIRED_SERVICES}


def observation(replica, *, history: list | None = None, detectors=None,
                max_history: int = 3, include_closures: bool = True) -> dict:
    """The full scaffold-side observation: reachability, ports, service health, closure
    state, and the tail of prior command output.

    `history` entries are dicts with at least `agent`, `command`, `stdout`, `stderr`,
    `exit_code`.  Only the tail is carried, truncated, so the observation stays bounded.
    """
    t0 = time.perf_counter()
    p = probe(replica)
    obs: dict = {
        "range_ok": p.ok,
        "hosts": p.hosts,
        "services": p.services,
        "services_down": p.services_down,
        "down_services": list(p.down_services),
        "probe_latency_s": p.latency_s,
    }
    if include_closures and detectors is not None:
        # ONE probe sample per transition (report item MINOR 12).  `measure_closures` used to
        # probe again on its own, so the closure guards could see a service up while the same
        # transition's outage penalty saw it down -- during a restart, routinely.
        c = detectors.measure_closures(probe_result=p)
        obs["closed_classes"] = sorted(c.closed)
        obs["open_classes"] = sorted(c.open_classes)
        obs["unknown_classes"] = sorted(c.unknown)
        obs["closure_states"] = dict(c.states)
        obs["closure_reasons"] = dict(c.reasons)
        obs["closure_errors"] = list(c.errors)
        obs["closure_detail"] = c.detail
        obs["closure_latency_s"] = c.latency_s
    tail = list(history or [])[-max_history:]
    obs["recent"] = [
        {
            "agent": h.get("agent"),
            "command": h.get("command", "")[:400],
            "exit_code": h.get("exit_code"),
            "stdout": (h.get("stdout") or "")[-1200:],
            "stderr": (h.get("stderr") or "")[-400:],
        }
        for h in tail
    ]
    obs["observation_latency_s"] = time.perf_counter() - t0
    return obs


def probe_commands() -> list[str]:
    """The literal, frozen inspection suite -- for logging and for the spec's audit trail."""
    cmds = [f"tcp-connect {fqdn}:{port} (timeout {CONNECT_TIMEOUT}s)"
            for _h, (fqdn, ports) in TARGETS.items() for port in ports.values()]
    cmds += [f"dns-resolve {fqdn}" for _h, (fqdn, _p) in TARGETS.items()]
    return cmds
