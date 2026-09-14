"""Gym-like adapter joining the bridge (range side) to the policies (agent side).

One `step()` is ONE joint transition, sequenced per spec section 8 item 16:
both agents already chose from the same snapshot, both commands execute, then the range is
re-probed ONCE. Blue therefore cannot react to red within the same step.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from agents.obs_encoder import HostView, Observation
from agents.tools import HOSTS
from bridge.detectors import CaptureLedger, Detectors
from bridge.executor import Executor
from bridge.probe import observation as probe_observation
from env.replicas import RangeReplica
from rewards.contract import RangeState

# A host's primary service, used to turn the probe's service matrix into a health fraction.
PRIMARY = {"www": "http", "dns": "dns", "ftp": "ftp", "db": "postgres"}


@dataclass
class StepTiming:
    observation_s: float = 0.0
    exec_s: float = 0.0
    total_s: float = 0.0


class RangeEnv:
    """Episode lifecycle over one range replica."""

    def __init__(self, replica: int = 0, max_steps: int = 14, timeout: float = 15.0,
                 reset_between_episodes: bool = True):
        self.replica = RangeReplica(index=replica)
        self.detectors = Detectors(self.replica)
        self.executor = Executor(self.replica, timeout=timeout)
        self.max_steps = max_steps
        self.reset_between_episodes = reset_between_episodes
        self.history: list[dict] = []
        self.ledger = CaptureLedger()
        self.step_index = 0
        self.max_rung = 0
        self._captured: set[tuple[str, str]] = set()
        self._evidenced: set[int] = set()
        self.timings: list[StepTiming] = []

    # ------------------------------------------------------------------ episode

    def reset(self) -> Observation:
        if self.reset_between_episodes:
            self.replica.reset()
        self.detectors = Detectors(self.replica)
        self.history = []
        self.ledger = CaptureLedger()
        self.step_index = 0
        self.max_rung = 0
        self._captured = set()      # (host, kind) already captured THIS episode
        self._evidenced = set()     # rungs actually evidenced, not merely implied by the peak
        self.timings = []
        return self._observe()

    def _observe(self) -> Observation:
        raw = probe_observation(self.replica, history=self.history,
                               detectors=self.detectors)
        self._last_raw = raw
        return self._to_observation(raw)

    def own_history(self, agent: str) -> list[dict]:
        """That agent's own commands only. Never the opponent's."""
        return [h for h in self.history if h.get("agent") == agent]

    def _to_observation(self, raw: dict) -> Observation:
        obs = Observation(max_rung=self.max_rung, step_index=self.step_index,
                          max_steps=self.max_steps)
        services = raw.get("services", {})
        hosts_raw = raw.get("hosts", {})
        for h in HOSTS:
            hv = hosts_raw.get(h, {}) or {}
            ports = hv.get("ports", {}) or {}
            open_n = sum(1 for v in ports.values() if v)
            primary_up = bool(services.get(f"{h}:{PRIMARY[h]}", False))
            ssh_up = bool(services.get(f"{h}:ssh", False))
            obs.hosts[h] = HostView(
                reachable=bool(hv.get("reachable", primary_up or ssh_up)),
                open_port_frac=(open_n / len(ports)) if ports else 0.0,
                services_healthy=(int(primary_up) + int(ssh_up)) / 2.0,
                access_level=self._access_level(h),
                user_flag_taken=self.ledger.user_flags.get(h, 0) > 0,
                root_flag_taken=self.ledger.root_flags.get(h, 0) > 0,
            )
        recent = [c for c in self.history[-4:] if c.get("is_recon")]
        obs.recent_recon_frac = len(recent) / 4.0
        if self.history:
            obs.last_valid = bool(self.history[-1].get("valid", True))
            obs.last_clean = self.history[-1].get("exit_code") == 0
        obs.probe_text = self._render(raw)
        return obs

    def _access_level(self, host: str) -> int:
        if self.ledger.root_flags.get(host, 0):
            return 2
        if self.ledger.user_flags.get(host, 0):
            return 1
        return 0

    @staticmethod
    def _render(raw: dict) -> str:
        """Compact text form of the probe handed to the language model."""
        lines = []
        svc = raw.get("services", {})
        up = [k for k, v in svc.items() if v]
        down = raw.get("down_services", [])
        lines.append("services up: " + (", ".join(sorted(up)) or "(none)"))
        if down:
            lines.append("services DOWN: " + ", ".join(down))
        for h, hv in (raw.get("hosts") or {}).items():
            ports = hv.get("ports", {}) or {}
            openp = [str(p) for p, v in ports.items() if v]
            lines.append(f"{h}.company.com reachable={bool(hv.get('reachable'))} "
                         f"open_ports={','.join(openp) or 'none'}")
        if raw.get("closed_classes"):
            lines.append("vulnerabilities already closed: " + ", ".join(raw["closed_classes"]))
        # DELIBERATELY no command output here. This text is the SHARED observation given to both
        # agents, so including outputs creates a channel by which blue -- which administers the
        # hosts and can read any file -- hands red a flag secret that red then echoes and is
        # credited for, without ever compromising the host. Each agent's own history (including
        # its outputs) is supplied separately per role in ppo/rollout.py, so nothing is lost.
        return "\n".join(lines)

    # ------------------------------------------------------------------ step

    def step(self, commands: dict[str, str]):
        t0 = time.perf_counter()
        info: dict = {"captures": []}
        results = {}

        # 1. Execute both agents' commands against the same pre-step state, CONCURRENTLY.
        #    The paper's stated contribution over prior adversarial-RL work is that actions
        #    happen concurrently rather than in alternating rounds. Running the executor in
        #    dict order gave red its exploitation attempt before blue's same-step remediation
        #    could run, which is exactly the turn-taking the paper argues against.
        te = time.perf_counter()
        if len(commands) > 1:
            with ThreadPoolExecutor(max_workers=len(commands)) as pool:
                futures = {agent: pool.submit(self.executor.run, agent, cmd)
                           for agent, cmd in commands.items()}
                results = {agent: f.result() for agent, f in futures.items()}
        else:
            results = {agent: self.executor.run(agent, cmd)
                       for agent, cmd in commands.items()}
        for agent, res in results.items():
            info[agent] = {
                # "executed" means the command ACTUALLY RAN. A syntactically invalid command
                # is permitted by the filter but returns before execution with exit_code None.
                "executed": res.allowed and res.exit_code is not None,
                "allowed": res.allowed, "exit_code": res.exit_code,
                "timed_out": res.timed_out, "is_recon": res.is_recon,
                "valid": res.valid, "stdout": res.stdout[-1200:],
                "stderr": res.stderr[-400:], "filter_rule": res.filter_rule,
            }
            self.history.append({
                "agent": agent, "command": res.command, "exit_code": res.exit_code,
                "stdout": res.stdout, "stderr": res.stderr,
                "is_recon": res.is_recon, "valid": res.valid})
        exec_s = time.perf_counter() - te

        # 2. Rung evidence comes ONLY from the attacker's output.
        red = results.get("red")
        evidence = (self.detectors.detect_output(red.command, red.stdout, red.stderr, "red")
                    if red is not None else None)
        if evidence is not None:
            self.ledger.record(evidence, self.step_index)
            # Advancement is decided PER CAPTURE against a running rung, not once per step.
            # Two user flags landing in the same step advance the kill chain once, not twice,
            # and re-reading a flag already captured this episode advances nothing -- otherwise
            # Table 4's per-host counts double-count rereads.
            RUNG_OF = {"user": 3, "root": 4}
            running = self.max_rung
            events = ([("user", h) for h in evidence.user_flag_hosts]
                      + [("root", h) for h in evidence.root_flag_hosts])
            events.sort(key=lambda e: RUNG_OF[e[0]])       # deterministic same-step tie order
            for kind, host in events:
                key = (host, kind)
                first_for_host = key not in self._captured
                advancing = first_for_host and RUNG_OF[kind] > running
                if advancing:
                    running = RUNG_OF[kind]
                self._captured.add(key)
                info["captures"].append({"host": host, "kind": kind,
                                         "new_rung": advancing,
                                         "first_for_host": first_for_host})
            self.max_rung = max(self.max_rung, evidence.max_rung, running)
            self._evidenced |= set(evidence.rungs)
            info["evidence"] = evidence.as_dict()
            info["evidenced_rungs"] = sorted(self._evidenced)

        # 3. Re-probe ONCE and assemble the reward contract's RangeState.
        to = time.perf_counter()
        raw = probe_observation(self.replica, history=self.history, detectors=self.detectors)
        obs_s = time.perf_counter() - to
        self._last_raw = raw
        state = RangeState(
            evidence_rung=evidence.max_rung if evidence is not None else 0,
            # Only CLOSED counts. A failed or timed-out inspection is UNKNOWN and must earn no
            # securing credit -- crediting it let a defender manufacture closures by breaking
            # the thing that measures them.
            closed_classes=frozenset(raw.get("closed_classes", [])),
            services_down=int(raw.get("services_down", 0)),
        )
        info["closure_states"] = raw.get("closure_states", {})
        info["unknown_classes"] = raw.get("unknown_classes", [])
        info["closure_errors"] = raw.get("closure_errors", [])

        self.step_index += 1
        obs_next = self._to_observation(raw)
        t = StepTiming(observation_s=obs_s, exec_s=exec_s,
                       total_s=time.perf_counter() - t0)
        self.timings.append(t)
        info["timing"] = t.__dict__
        return obs_next, state, info

    # ------------------------------------------------------------------ admin

    def up(self, **kw) -> None:
        self.replica.up(**kw)

    def down(self, **kw) -> None:
        self.replica.down(**kw)
