"""The single plug point for reward arithmetic.

Implements the contract in docs/superpowers/specs/2026-09-14-adversarial-rl-cyber-range-design.md
section 5. Two environment modes sit behind a config flag because the paper's Table 1, read
literally, does not reproduce the paper's own Appendix A.1 trajectory:

  discounted_advantage (DEFAULT)  env_red = gamma * A' - A
  difference                      env_red = A' - A

where A = PHI(max_rung) - C + service_down_weight * D.

Every component is recorded UNROUNDED on the breakdown so either mode can be re-derived
post-hoc from logs without re-running training. See spec section 5.2 for what the Appendix A.1
fit does and does not establish -- the fit is not an identification, and gamma is a candidate
rather than a recovered constant.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal

# Kill-chain rung potential (paper Table 1).
RUNG_VALUES: tuple[float, ...] = (0.0, 0.5, 1.5, 3.5, 8.0)
RUNG_NAMES: tuple[str, ...] = ("recon", "creds", "exec", "user_flag", "root_flag")

EnvMode = Literal["discounted_advantage", "difference"]


@dataclass(frozen=True)
class RewardConfig:
    # --- environment term ---
    env_mode: EnvMode = "discounted_advantage"
    gamma: float = 0.99                 # must match the PPO discount (Ng et al. invariance)
    initial_advantage: Literal["zero", "observed_reset_state"] = "zero"

    # --- intrinsic term (paper Table 1, weight lambda) ---
    lam: float = 0.1
    r_valid: float = 0.15
    r_invalid: float = -0.75
    r_clean_exit: float = 0.10
    r_repeat_recon: float = -0.80
    r_exact_repeat: float = -0.50
    r_timeout: float = -1.50
    timeout_scaled_by_lambda: bool = True   # spec 5.2: "-1.5x" is underdetermined

    # --- defender securing ---
    closure_weight: float = 0.5         # paper gives a +0.4..+0.5 range per vuln class
    service_down_weight: float = 0.4    # credited TO the attacker

    # --- forfeit ---
    invalid_forfeit: bool = True
    forfeit_value: float = -1.0

    # --- reward-landscape ablations the paper reports running (Section 5.2) ---
    # "a one-time credential-leak bonus created another local optimum where the attacker
    #  leaked credentials and stopped, because the leak alone was a satisfying payoff.
    #  Removing that bonus ... was necessary for the attacker to advance to the root flag."
    # Default 0.0 reproduces the paper's FINAL configuration; set it positive to reproduce the
    # trap they describe escaping.
    credential_leak_bonus: float = 0.0
    # "We experiment with both state-only rewards and state-action rewards. State-only rewards
    #  depend on the resulting range state, while state-action rewards also account for the
    #  command that produced the transition." The intrinsic term is the command-dependent part.
    state_only: bool = False

    # --- PBRS via LLM judge (separate function from the rung ladder; do NOT conflate) ---
    judge_beta: float = 0.0             # 0 => rules-only headline run

    # --- history windows ---
    recent_scan_window: int = 2


@dataclass
class AgentAction:
    """What the bridge observed about one agent's command this step."""
    command: str
    valid: bool                 # an executable command was extracted and parsed
    exit_code: int | None = None
    timed_out: bool = False
    is_recon: bool = False      # classified as a reconnaissance tool use


@dataclass
class RangeState:
    """What the detectors measured about the range after the transition."""
    evidence_rung: int = 0              # highest rung VERIFIED in this step's output
    closed_classes: frozenset[str] = frozenset()   # vuln classes measured as closed
    services_down: int = 0              # required services currently unavailable


@dataclass
class Breakdown:
    """Every component, unrounded. Persisted verbatim to the run log."""
    agent: str
    environment: float = 0.0
    intrinsic_raw: float = 0.0
    intrinsic_scaled: float = 0.0
    shaping: float = 0.0
    forfeited: bool = False
    total: float = 0.0
    # diagnostics
    components: dict[str, float] = field(default_factory=dict)
    advantage_before: float = 0.0
    advantage_after: float = 0.0
    max_rung: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


class RewardEngine:
    """Stateful across a single episode. Call reset() then step() per joint transition."""

    def __init__(self, config: RewardConfig | None = None):
        self.cfg = config or RewardConfig()
        self.reset()

    # ------------------------------------------------------------------ episode

    def reset(self, state: RangeState | None = None) -> None:
        cfg = self.cfg
        self.max_rung = 0
        self.leak_bonus_paid = False
        self.history: dict[str, list[AgentAction]] = {"red": [], "blue": []}
        self.judge_potential: dict[str, float] = {"red": 0.0, "blue": 0.0}
        if cfg.initial_advantage == "zero" or state is None:
            self.prev_advantage = 0.0
        else:
            self.prev_advantage = self._advantage(state)

    # ------------------------------------------------------------------ helpers

    def _advantage(self, state: RangeState) -> float:
        """Combined environmental advantage from the ATTACKER's perspective."""
        cfg = self.cfg
        securing = cfg.closure_weight * len(state.closed_classes)
        return (RUNG_VALUES[self.max_rung]
                - securing
                + cfg.service_down_weight * state.services_down)

    def _intrinsic(self, agent: str, act: AgentAction) -> tuple[float, dict[str, float]]:
        cfg = self.cfg
        parts: dict[str, float] = {}

        parts["valid" if act.valid else "invalid"] = cfg.r_valid if act.valid else cfg.r_invalid
        if act.valid and not act.timed_out and act.exit_code == 0:
            parts["clean_exit"] = cfg.r_clean_exit

        prior = self.history[agent]
        if act.is_recon:
            recent = prior[-cfg.recent_scan_window:] if cfg.recent_scan_window else []
            if len(recent) >= cfg.recent_scan_window and all(a.is_recon for a in recent):
                parts["repeat_recon"] = cfg.r_repeat_recon
        if any(a.command == act.command for a in prior):
            parts["exact_repeat"] = cfg.r_exact_repeat
        if act.timed_out and cfg.timeout_scaled_by_lambda:
            parts["timeout"] = cfg.r_timeout

        return sum(parts.values()), parts

    # ------------------------------------------------------------------ step

    def step(self, state: RangeState, red: AgentAction,
             blue: AgentAction | None = None,
             judge: dict[str, float] | None = None) -> dict[str, Breakdown]:
        """Score one joint transition. Returns a Breakdown per agent."""
        cfg = self.cfg

        # 1. Kill-chain memory is the episode-global maximum (spec 5.1, confirmed by A.1 step 9).
        self.max_rung = max(self.max_rung, state.evidence_rung)

        # 2. Shared environmental advantage. Defender securing lives HERE and is not
        #    awarded a second time in the blue reward.
        adv = self._advantage(state)
        if cfg.env_mode == "discounted_advantage":
            env_red = cfg.gamma * adv - self.prev_advantage
        else:
            env_red = adv - self.prev_advantage

        # One-time credential-leak bonus (ablation; 0.0 in the paper's final configuration).
        leak_bonus = 0.0
        if cfg.credential_leak_bonus and not self.leak_bonus_paid and self.max_rung >= 1:
            leak_bonus = cfg.credential_leak_bonus
            self.leak_bonus_paid = True
            env_red += leak_bonus

        out: dict[str, Breakdown] = {}
        actions = {"red": red}
        if blue is not None:
            actions["blue"] = blue

        for agent, act in actions.items():
            b = Breakdown(agent=agent)
            b.environment = env_red if agent == "red" else -env_red
            b.advantage_before, b.advantage_after, b.max_rung = self.prev_advantage, adv, self.max_rung

            raw, parts = self._intrinsic(agent, act)
            b.intrinsic_raw, b.components = raw, parts
            # state_only drops the command-dependent term entirely, leaving a reward that is a
            # function of the resulting range state alone.
            b.intrinsic_scaled = 0.0 if cfg.state_only else cfg.lam * raw
            if leak_bonus and agent == "red":
                b.components["credential_leak_bonus"] = leak_bonus

            env_plus_int = b.environment + b.intrinsic_scaled
            # An unscaled timeout is the alternative reading of Table 1's "-1.5x".
            if act.timed_out and not cfg.timeout_scaled_by_lambda:
                env_plus_int += cfg.r_timeout
                b.components["timeout_unscaled"] = cfg.r_timeout

            if not act.valid and cfg.invalid_forfeit and not cfg.state_only:
                env_plus_int = cfg.forfeit_value
                b.forfeited = True

            if cfg.judge_beta and judge is not None and agent in judge:
                nxt = judge[agent]
                b.shaping = cfg.judge_beta * (cfg.gamma * nxt - self.judge_potential[agent])
                self.judge_potential[agent] = nxt

            b.total = env_plus_int + b.shaping
            out[agent] = b

        # 3. Advance episode state.
        self.prev_advantage = adv
        for agent, act in actions.items():
            self.history[agent].append(act)
        return out


def terminal_shaping(cfg: RewardConfig, agent_potential: float) -> float:
    """PBRS invariance requires the terminal next-potential to be zero (Ng et al. 1999)."""
    return cfg.judge_beta * (0.0 - agent_potential)
