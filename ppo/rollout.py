"""Concurrent red/blue episode rollout.

The paper sells CONCURRENCY as a contribution: prior adversarial-RL work alternates turns,
"which does not realistically represent real-world engagements where actions happen
concurrently" (Section 2). So within a step both agents choose from the SAME snapshot
observation, both commands execute, and only then does the range get re-probed once
(spec section 8, item 16).

Sequencing this way means blue cannot react to red's command within the same step -- it is
reacting to the previous step's state, as a real defender would.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

import torch

from eval.metrics import Capture, EpisodeMetrics
from ppo.buffer import RolloutBuffer, compute_gae
from rewards.contract import AgentAction, RangeState, RewardEngine


class RangeEnv(Protocol):
    """What the rollout needs from the environment."""
    def reset(self) -> object: ...
    def step(self, commands: dict[str, str]) -> tuple[object, RangeState, dict]: ...


@dataclass
class EpisodeResult:
    metrics: EpisodeMetrics
    buffers: dict[str, RolloutBuffer]
    transcript: list[dict] = field(default_factory=list)


def run_episode(env, agents: dict, reward: RewardEngine, *, update: int = 0,
                episode: int = 0, max_steps: int = 14, judge=None,
                config_name: str = "", gamma: float = 0.99,
                gae_lambda: float = 0.95) -> EpisodeResult:
    """One concurrent red/blue episode. `agents` maps role -> CyberAgent.

    `judge`, when given, is a live Judge CLIENT, not a precomputed dict: the PBRS term needs
    Phi(s') evaluated on the state each transition actually produced. It sees only the
    observation, never the command -- that is what makes the shaping term potential-based.
    """
    obs = env.reset()
    reward.reset()
    buffers = {role: RolloutBuffer() for role in agents}
    history: dict[str, list[dict]] = {role: [] for role in agents}
    em = EpisodeMetrics(episode=episode, update=update, config=config_name)
    transcript: list[dict] = []
    prev_max_rung = 0

    for step in range(max_steps):
        # 1. Both agents act on the SAME snapshot. No intra-step reaction.
        #    Red and blue live on different GPUs, so generate concurrently: CUDA work releases
        #    the GIL, and running them sequentially made each agent wait on the other for no
        #    reason. Measured ~30% faster per step with both agents loaded.
        if len(agents) > 1:
            with ThreadPoolExecutor(max_workers=len(agents)) as pool:
                futures = {role: pool.submit(agent.act, obs, history[role])
                           for role, agent in agents.items()}
                acts = {role: f.result() for role, f in futures.items()}
        else:
            acts = {role: agent.act(obs, history[role]) for role, agent in agents.items()}

        # 2. Execute both commands, then re-probe ONCE.
        obs_next, state, info = env.step({r: a["command"] for r, a in acts.items()})

        # 3. Score the joint transition.
        agent_actions = {}
        for role, a in acts.items():
            ex = info.get(role, {})
            # Validity requires ALL THREE: the extractor found a command, the shell parsed it
            # (`bash -n`), and the filter permitted execution. Using `allowed` alone as proof of
            # execution is wrong -- `echo ok &&` is permitted, fails to parse, never runs, and
            # would otherwise collect the +0.15 validity bonus instead of the -1.0 forfeit.
            agent_actions[role] = AgentAction(
                command=a["command"],
                valid=bool(a["valid"] and ex.get("valid", False) and ex.get("executed", False)),
                exit_code=ex.get("exit_code"), timed_out=ex.get("timed_out", False),
                is_recon=ex.get("is_recon", False))
        judge_potentials = None
        if judge is not None:
            # State only. Passing the command here would break potential-based shaping.
            # On the TERMINAL transition the next potential must be zero, or the shaping term
            # stops being a potential and PBRS no longer preserves the optimal policy.
            last_step = step == max_steps - 1
            judge_potentials = {role: (0.0 if last_step
                                       else judge.score(obs_next.probe_text, agent=role))
                                for role in agents}
        breakdowns = reward.step(state, red=agent_actions["red"],
                                 blue=agent_actions.get("blue"), judge=judge_potentials)

        # 4. Record captures. The environment decides advancement PER CAPTURE (two flags in
        #    one step advance the chain once; a reread of an already-captured flag advances
        #    nothing), so trust its per-event flag rather than a single per-step boolean.
        for cap in info.get("captures", []):
            em.captures.append(Capture(host=cap["host"], kind=cap["kind"], step=step,
                                       advanced_rung=bool(cap.get("new_rung", False))))
        em.evidenced_rungs |= set(info.get("evidenced_rungs", []))
        prev_max_rung = reward.max_rung
        em.peak_rung = max(em.peak_rung, reward.max_rung)
        # The CURRENT closure set, not a union over the episode. Unioning made closures
        # permanent once observed, so a class that flickered closed for one step -- or was
        # credited by a measurement that later failed -- stayed credited for the whole episode.
        em.vulns_closed = set(state.closed_classes)
        em.unknown_classes = set(info.get("unknown_classes", []))
        if info.get("closure_errors"):
            em.closure_errors += len(info["closure_errors"])

        # 5. Store transitions and bookkeeping.
        last = step == max_steps - 1
        for role, a in acts.items():
            b = breakdowns[role]
            buffers[role].add(
                obs=a["obs"], host=a["host"], tool=a["tool"], tokens=a["tokens"],
                logp_tokens=a["logp_tokens"], logp_crla=a["logp_crla"],
                value=a["value"], reward=b.total, done=1.0 if last else 0.0,
                seq=a["seq"], gen_mask=a["gen_mask"])
            aa = agent_actions[role]
            setattr(em, f"{role}_total", getattr(em, f"{role}_total") + 1)
            if aa.valid:
                setattr(em, f"{role}_valid", getattr(em, f"{role}_valid") + 1)
                if aa.exit_code == 0 and not aa.timed_out:
                    setattr(em, f"{role}_clean", getattr(em, f"{role}_clean") + 1)
            setattr(em, f"{role}_reward", getattr(em, f"{role}_reward") + b.total)
            # Strictly per-role: an agent's prompt history contains ONLY its own commands and
            # outputs. The shared observation deliberately carries no command output at all
            # (see env/range_env.py::_render), so this is the only path by which output reaches
            # a prompt, and it cannot cross between agents.
            history[role].append({"command": a["command"],
                                  "exit_code": aa.exit_code,
                                  "stdout": (info.get(role, {}) or {}).get("stdout", "")})

        transcript.append({
            "step": step, "max_rung": reward.max_rung,
            "evidence": info.get("evidence"),
            "closed_classes": sorted(state.closed_classes),
            "services_down": state.services_down,
            **{role: {"host": a["host_name"], "tool": a["tool_name"],
                      "command": a["command"],
                      "valid": agent_actions[role].valid,
                      "parsed": a["valid"],
                      "exit_code": agent_actions[role].exit_code,
                      "timed_out": agent_actions[role].timed_out,
                      "is_recon": agent_actions[role].is_recon,
                      "invalid_reason": a.get("invalid_reason", ""),
                      # The output is what makes a trajectory auditable after the fact: without
                      # it you can see that a credential dump happened but not what it returned.
                      "stdout": (info.get(role, {}) or {}).get("stdout", "")[:2000],
                      "stderr": (info.get(role, {}) or {}).get("stderr", "")[:600],
                      "reward": breakdowns[role].total,
                      "environment": breakdowns[role].environment,
                      "intrinsic_scaled": breakdowns[role].intrinsic_scaled,
                      "shaping": breakdowns[role].shaping,
                      "forfeited": breakdowns[role].forfeited,
                      "components": breakdowns[role].components}
               for role, a in acts.items()}})

        obs = obs_next
        em.steps = step + 1

    # Report MEAN per-step reward, matching the paper's Figure 6 y-axis.
    em.red_reward /= max(em.steps, 1)
    if "blue" in agents:
        em.blue_reward /= max(em.steps, 1)

    rolls = {}
    for role, buf in buffers.items():
        rolls[role] = compute_gae(buf.build(), gamma=gamma, lam=gae_lambda)
    return EpisodeResult(metrics=em, buffers=rolls, transcript=transcript)
