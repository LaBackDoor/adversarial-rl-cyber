"""The CRLA cascade: a host head, then a tool head conditioned on the chosen host.

Tran et al. (2022) use a binary segment tree over DQN agents. The paper we are reproducing
describes something simpler -- "a target-host selection head followed by a tool-selection
head" trained with PPO, not DQN -- so that is what we implement (spec section 8, item 5).

Illegal (host, tool) pairs are MASKED OUT of the distribution rather than penalised, so no
probability mass is ever assigned to e.g. (db, web_exploit).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from agents.obs_encoder import OBS_DIM
from agents.tools import HOSTS, tool_mask, tools_for

NEG_INF = torch.finfo(torch.float32).min


class CRLAHeads(nn.Module):
    def __init__(self, role: str, hidden: int = 128, host_emb_dim: int = 32):
        super().__init__()
        self.role = role
        self.n_tools = len(tools_for(role))
        self.trunk = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(),
                                   nn.Linear(hidden, hidden), nn.Tanh())
        self.host_head = nn.Linear(hidden, len(HOSTS))
        self.host_emb = nn.Embedding(len(HOSTS), host_emb_dim)
        self.tool_head = nn.Sequential(nn.Linear(hidden + host_emb_dim, hidden), nn.Tanh(),
                                       nn.Linear(hidden, self.n_tools))
        self.value_head = nn.Linear(hidden, 1)
        # Register the legality mask as a buffer so it follows .to(device).
        self.register_buffer("legal", torch.stack([tool_mask(role, i)
                                                   for i in range(len(HOSTS))]))

    def forward(self, obs: torch.Tensor):
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        h = self.trunk(obs)
        return h, self.host_head(h), self.value_head(h).squeeze(-1)

    def tool_logits(self, h: torch.Tensor, host: torch.Tensor) -> torch.Tensor:
        logits = self.tool_head(torch.cat([h, self.host_emb(host)], dim=-1))
        return logits.masked_fill(~self.legal[host], NEG_INF)

    def distributions(self, obs: torch.Tensor, host: torch.Tensor | None = None):
        """Returns (host_dist, tool_dist, value). Samples a host if none is supplied."""
        h, host_logits, value = self.forward(obs)
        host_dist = torch.distributions.Categorical(logits=host_logits)
        if host is None:
            host = host_dist.sample()
        tool_dist = torch.distributions.Categorical(logits=self.tool_logits(h, host))
        return host_dist, tool_dist, value, host
