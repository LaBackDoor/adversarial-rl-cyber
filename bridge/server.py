"""The bridge process.

The paper tunnels agent commands over HTTP to a GCP VM.  We are entirely local, but the
PROCESS BOUNDARY is deliberately preserved (spec section 3): the trainer never reaches into
docker itself, it asks the bridge, and the bridge is the only component that executes,
filters, probes and detects.  Keeping that seam means the transport can be swapped for a real
network hop without touching anything above it.

Transport: a UNIX stream socket carrying newline-delimited JSON, one JSON object per line,
request and response.  `BridgeClient` is the in-process counterpart used by the tests and by
env/range_env.py.

Every request is served synchronously on its own connection thread; a session is single
agent-episode state (history, capture ledger, step counter) and is NOT thread-safe by design,
so the trainer must serialise its calls per replica -- which it does, because an episode is
inherently sequential.

Operations
    ping                      liveness
    policy                    the filter policy document, for the run log
    exec                      run one agent command (filtered, timed, detected)
    probe                     the fixed status suite
    observe                   probe + closures + recent command tails
    closures                  measured vulnerability closure
    state                     the RangeState the reward contract consumes
    captures                  the capture ledger (Table 4), separate from rung advancement
    episode_reset             snapshot-based range reset + fresh session state
    metrics                   per-episode rung advancement AND capture counts, separately
    shutdown                  stop the server
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import socketserver
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bridge import detectors as _detectors            # noqa: E402
from bridge import filter as cmd_filter               # noqa: E402
from bridge import probe as _probe                    # noqa: E402
from bridge.executor import Executor                  # noqa: E402
from env.replicas import RangeReplica                 # noqa: E402

DEFAULT_SOCKET_DIR = REPO_ROOT / "runs" / "bridge"


def socket_path(project: str = "cyberrl") -> Path:
    return DEFAULT_SOCKET_DIR / f"{project}.sock"


# --------------------------------------------------------------------------- session

@dataclass
class EpisodeMetrics:
    """Rung ADVANCEMENT and capture COUNT are different metrics (spec contradiction 7.1).

    The paper conflates them -- Table 4 reports FTP user flags = 0 while A.1 step 9 actually
    reads the FTP user flag, because telescoping had already claimed rung 3.  Both are logged
    here, neither derived from the other, or Table 4 cannot be reproduced.
    """
    step: int = 0
    max_rung: int = 0                       # episode-global max -> Table 3
    rung_first_step: dict[int, int] = field(default_factory=dict)
    rungs_evidenced: set = field(default_factory=set)
    blocked_commands: int = 0
    invalid_commands: int = 0

    def as_dict(self) -> dict:
        return {
            "steps": self.step,
            "rung_advancement": {
                "max_rung": self.max_rung,
                "reached": sorted(self.rungs_evidenced),
                "first_step_at_rung": {str(k): v for k, v in sorted(self.rung_first_step.items())},
                "note": "Table 3 metric: telescoped on episode-global max rung",
            },
            "blocked_commands": self.blocked_commands,
            "invalid_commands": self.invalid_commands,
        }


class BridgeSession:
    def __init__(self, replica: RangeReplica, *, timeout: float = 15.0,
                 enforce_filter: bool = True, history_limit: int = 64):
        self.replica = replica
        self.executor = Executor(replica, timeout=timeout, enforce_filter=enforce_filter)
        self.detectors = _detectors.Detectors(replica)
        self.history: list[dict] = []
        self.history_limit = history_limit
        self.metrics = EpisodeMetrics()
        self.lock = threading.Lock()

    # -------------------------------------------------------------- operations

    def op_ping(self, _req: dict) -> dict:
        return {"ok": True, "project": self.replica.project,
                "suffix": self.replica.suffix, "pid": os.getpid()}

    def op_policy(self, _req: dict) -> dict:
        return {"ok": True, "filter_policy": cmd_filter.policy_document(),
                "probe_suite": _probe.probe_commands(),
                "required_services": list(_probe.REQUIRED_SERVICES),
                "vuln_classes": list(_detectors.VULN_CLASSES),
                "command_timeout_s": self.executor.timeout}

    def op_exec(self, req: dict) -> dict:
        agent = req.get("agent", "red")
        command = req.get("command", "")
        result = self.executor.run(agent, command, timeout=req.get("timeout"),
                                   tool_label=req.get("tool_label"))
        self.metrics.step += 1
        if not result.allowed:
            self.metrics.blocked_commands += 1
        if not result.valid:
            self.metrics.invalid_commands += 1

        evidence = self.detectors.detect_output(
            command=result.command, stdout=result.stdout, stderr=result.stderr, agent=agent)
        if agent == "red":
            self.detectors.ledger.record(evidence, self.metrics.step)
            for r in evidence.rungs:
                self.metrics.rungs_evidenced.add(r)
                self.metrics.rung_first_step.setdefault(r, self.metrics.step)
            self.metrics.max_rung = max(self.metrics.max_rung, evidence.max_rung)

        entry = {"step": self.metrics.step, **result.as_dict(),
                 "evidence": evidence.as_dict()}
        self.history.append(entry)
        del self.history[:-self.history_limit]
        return {"ok": True, "result": result.as_dict(), "evidence": evidence.as_dict(),
                "action": {"command": result.command, "valid": result.valid,
                           "exit_code": result.exit_code, "timed_out": result.timed_out,
                           "is_recon": result.is_recon},
                "step": self.metrics.step}

    def op_probe(self, _req: dict) -> dict:
        return {"ok": True, "probe": _probe.probe(self.replica).as_dict()}

    def op_closures(self, _req: dict) -> dict:
        rep = self.detectors.measure_closures()
        return {"ok": True, "closed_classes": sorted(rep.closed),
                "open_classes": sorted(rep.open_classes),
                "unknown_classes": sorted(rep.unknown),
                "states": dict(rep.states), "reasons": dict(rep.reasons),
                "detail": rep.detail, "latency_s": rep.latency_s, "errors": rep.errors}

    def op_observe(self, req: dict) -> dict:
        obs = _probe.observation(
            self.replica, history=self.history, detectors=self.detectors,
            max_history=int(req.get("max_history", 3)),
            include_closures=bool(req.get("include_closures", True)))
        return {"ok": True, "observation": obs}

    def op_state(self, req: dict) -> dict:
        """RangeState for the reward contract, using this step's evidence."""
        pr = _probe.probe(self.replica)
        cl = self.detectors.measure_closures(probe_result=pr)
        rung = int(req.get("evidence_rung", 0))
        if req.get("use_last_evidence", True) and self.history:
            last = self.history[-1]
            if last.get("agent") == "red":
                rung = max(rung, int(last["evidence"]["max_rung"]))
        return {"ok": True,
                "range_state": {"evidence_rung": rung,
                                "closed_classes": sorted(cl.closed),
                                "services_down": pr.services_down},
                # Measurement failures are part of the record: a class that is UNKNOWN earns
                # no securing credit, and the run log has to say WHY rather than silently
                # showing one fewer closure.
                "closure_states": dict(cl.states),
                "unknown_classes": sorted(cl.unknown),
                "closure_errors": list(cl.errors),
                "probe_latency_s": pr.latency_s, "closure_latency_s": cl.latency_s}

    def op_captures(self, _req: dict) -> dict:
        return {"ok": True, "captures": self.detectors.ledger.as_dict(),
                "note": "capture COUNT (Table 4); rung advancement is reported by `metrics`"}

    def op_metrics(self, _req: dict) -> dict:
        return {"ok": True, "metrics": self.metrics.as_dict(),
                "captures": self.detectors.ledger.as_dict()}

    def op_episode_reset(self, req: dict) -> dict:
        elapsed = None
        if req.get("reset_range", True):
            elapsed = self.replica.reset()
        self.history.clear()
        self.metrics = EpisodeMetrics()
        self.detectors = _detectors.Detectors(self.replica)
        return {"ok": True, "reset_seconds": elapsed}

    OPS = {
        "ping": op_ping, "policy": op_policy, "exec": op_exec, "probe": op_probe,
        "observe": op_observe, "closures": op_closures, "state": op_state,
        "captures": op_captures, "metrics": op_metrics, "episode_reset": op_episode_reset,
    }

    def handle(self, req: dict) -> dict:
        op = req.get("op")
        fn = self.OPS.get(op)
        if fn is None:
            return {"ok": False, "error": f"unknown op {op!r}",
                    "ops": sorted(self.OPS) + ["shutdown"]}
        t0 = time.perf_counter()
        with self.lock:
            try:
                out = fn(self, req)
            except Exception as exc:  # never kill the bridge on one bad request
                return {"ok": False, "error": repr(exc), "op": op}
        out["op"] = op
        out.setdefault("server_latency_s", time.perf_counter() - t0)
        return out


# --------------------------------------------------------------------------- server

class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        session: BridgeSession = self.server.session      # type: ignore[attr-defined]
        for raw in self.rfile:
            raw = raw.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError as exc:
                self._send({"ok": False, "error": f"malformed request: {exc}"})
                continue
            if req.get("op") == "shutdown":
                self._send({"ok": True, "op": "shutdown"})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            self._send(session.handle(req))

    def _send(self, obj: dict) -> None:
        self.wfile.write((json.dumps(obj) + "\n").encode())
        self.wfile.flush()


class _Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class BridgeServer:
    def __init__(self, replica: RangeReplica, path: Path | None = None, **session_kw):
        self.replica = replica
        self.path = Path(path) if path else socket_path(replica.project)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        self.session = BridgeSession(replica, **session_kw)
        self._server = _Server(str(self.path), _Handler)
        self._server.session = self.session             # type: ignore[attr-defined]
        os.chmod(self.path, 0o600)
        self._thread: threading.Thread | None = None

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def start_background(self) -> "BridgeServer":
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread:
            self._thread.join(timeout=5)
        if self.path.exists():
            self.path.unlink()


# --------------------------------------------------------------------------- client

class BridgeError(RuntimeError):
    pass


class BridgeClient:
    """Thin JSON-over-UNIX-socket client.  Reconnects per call: episodes are sequential and
    a fresh connection removes a whole class of half-read-state bugs."""

    def __init__(self, path: Path | str, timeout: float = 120.0):
        self.path = str(path)
        self.timeout = timeout

    def call(self, op: str, **kwargs) -> dict:
        req = {"op": op, **kwargs}
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        try:
            s.connect(self.path)
            s.sendall((json.dumps(req) + "\n").encode())
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
        finally:
            s.close()
        if not buf:
            raise BridgeError(f"no response from bridge for op={op}")
        resp = json.loads(buf.decode().strip().splitlines()[-1])
        if not resp.get("ok", False):
            raise BridgeError(f"bridge op={op} failed: {resp.get('error')}")
        return resp

    # convenience wrappers
    def ping(self) -> dict: return self.call("ping")
    def policy(self) -> dict: return self.call("policy")
    def exec(self, agent: str, command: str, **kw) -> dict:
        return self.call("exec", agent=agent, command=command, **kw)
    def probe(self) -> dict: return self.call("probe")["probe"]
    def observe(self, **kw) -> dict: return self.call("observe", **kw)["observation"]
    def closures(self) -> dict: return self.call("closures")
    def state(self, **kw) -> dict: return self.call("state", **kw)
    def captures(self) -> dict: return self.call("captures")["captures"]
    def metrics(self) -> dict: return self.call("metrics")
    def episode_reset(self, **kw) -> dict: return self.call("episode_reset", **kw)
    def shutdown(self) -> None:
        try:
            self.call("shutdown")
        except BridgeError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replica", type=int, default=0)
    ap.add_argument("--socket", default=None)
    ap.add_argument("--timeout", type=float, default=15.0,
                    help="per-command execution limit in seconds")
    ap.add_argument("--no-filter", action="store_true",
                    help="log filter verdicts but execute anyway (NOT for training)")
    args = ap.parse_args()

    replica = RangeReplica(args.replica)
    server = BridgeServer(replica, path=args.socket, timeout=args.timeout,
                          enforce_filter=not args.no_filter)
    print(f"bridge listening on {server.path} (project={replica.project})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
