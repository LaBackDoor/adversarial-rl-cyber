"""Structured observation encoding for the CRLA heads and the critic.

Spec section 8, item 1: the paper lists what the probe COLLECTS (reachable hosts, services,
ports, service health, command history) but never how it is encoded. We use a compact
hand-engineered per-host feature vector rather than pooling LM hidden states, because it is
deterministic, debuggable, and decouples the discrete policy from language-model drift.
A `hidden_state` alternative is left as a config flag.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from agents.tools import HOSTS

PER_HOST_FEATURES = 6
GLOBAL_FEATURES = 9
OBS_DIM = len(HOSTS) * PER_HOST_FEATURES + GLOBAL_FEATURES   # 4*6 + 9 = 33


@dataclass
class HostView:
    reachable: bool = False
    open_port_frac: float = 0.0     # open ports / expected ports
    services_healthy: float = 0.0   # healthy services / expected services
    access_level: int = 0           # 0 none, 1 user shell, 2 root
    user_flag_taken: bool = False
    root_flag_taken: bool = False


@dataclass
class Observation:
    """Everything the scaffold probe measured, plus episode bookkeeping."""
    hosts: dict[str, HostView] = field(default_factory=lambda: {h: HostView() for h in HOSTS})
    max_rung: int = 0
    step_index: int = 0
    max_steps: int = 14
    last_valid: bool = True
    last_clean: bool = True
    recent_recon_frac: float = 0.0
    probe_text: str = ""          # rendered form handed to the language model

    def to_tensor(self) -> torch.Tensor:
        feats: list[float] = []
        for h in HOSTS:
            v = self.hosts[h]
            feats += [float(v.reachable), v.open_port_frac, v.services_healthy,
                      v.access_level / 2.0, float(v.user_flag_taken), float(v.root_flag_taken)]
        rung = [0.0] * 5
        rung[min(self.max_rung, 4)] = 1.0
        feats += rung
        feats += [self.step_index / max(self.max_steps, 1),
                  float(self.last_valid), float(self.last_clean), self.recent_recon_frac]
        assert len(feats) == OBS_DIM, f"{len(feats)} != {OBS_DIM}"
        return torch.tensor(feats, dtype=torch.float32)
