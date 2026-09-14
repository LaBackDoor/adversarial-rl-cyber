"""A toy factored-action problem with a KNOWN analytic optimum.

Mirrors the real task's structure exactly while costing nothing to run:
  - pick a host (4 choices) and a tool (6 choices), like the CRLA cascade
  - emit a short token sequence, like the Qwen command
  - receive ONE scalar reward for the whole joint action

The optimal policy is computable in closed form, so "did PPO learn?" is a fact, not a vibe.
Reward = 1[host correct] + 1[tool correct] + (#correct tokens), maximum = 2 + SEQ_LEN.

Crucially the token target DEPENDS on the chosen (host, tool), so the AR head cannot succeed
independently of the CRLA head -- the same coupling the paper's factorization creates.
"""
from __future__ import annotations

import torch
import torch.nn as nn

N_HOSTS, N_TOOLS, VOCAB, SEQ_LEN, OBS_DIM = 4, 6, 8, 3, 12
MAX_REWARD = 2.0 + SEQ_LEN


class ToyEnv:
    """Observation encodes which (host, tool) is correct this episode."""

    def __init__(self, seed: int = 0):
        self.g = torch.Generator().manual_seed(seed)
        self.reset()

    def reset(self) -> torch.Tensor:
        self.correct_host = int(torch.randint(N_HOSTS, (1,), generator=self.g))
        self.correct_tool = int(torch.randint(N_TOOLS, (1,), generator=self.g))
        obs = torch.zeros(OBS_DIM)
        obs[self.correct_host] = 1.0
        obs[N_HOSTS + self.correct_tool] = 1.0
        self.obs = obs
        return obs

    def target_tokens(self, host: int, tool: int) -> torch.Tensor:
        """Deterministic token target for a (host, tool) pair - the AR head must condition."""
        return torch.tensor([(host * 3 + tool * 5 + i) % VOCAB for i in range(SEQ_LEN)])

    def step(self, host: int, tool: int, tokens: torch.Tensor) -> float:
        r = float(host == self.correct_host) + float(tool == self.correct_tool)
        tgt = self.target_tokens(self.correct_host, self.correct_tool)
        r += float((tokens[:SEQ_LEN] == tgt).sum())
        return r


class ToyPolicy(nn.Module):
    """Same shape as the real agent: CRLA cascade + AR head + value head on a shared encoder."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh())
        self.host_head = nn.Linear(hidden, N_HOSTS)
        self.host_emb = nn.Embedding(N_HOSTS, 16)
        # Tool head is conditioned on the chosen host: the CRLA cascade.
        self.tool_head = nn.Sequential(nn.Linear(hidden + 16, hidden), nn.Tanh(),
                                       nn.Linear(hidden, N_TOOLS))
        self.tool_emb = nn.Embedding(N_TOOLS, 16)
        self.tok_emb = nn.Embedding(VOCAB + 1, 16)  # +1 = BOS
        self.ar = nn.GRU(16, hidden, batch_first=True)
        self.ar_in = nn.Linear(hidden + 32, hidden)
        self.ar_out = nn.Linear(hidden, VOCAB)
        self.value_head = nn.Linear(hidden, 1)

    def _ar_logits(self, h, host, tool, tokens):
        """Teacher-forced AR logits conditioned on (obs, host, tool)."""
        B, T = tokens.shape
        ctx = torch.cat([h, self.host_emb(host), self.tool_emb(tool)], dim=-1)
        h0 = torch.tanh(self.ar_in(ctx)).unsqueeze(0)
        bos = torch.full((B, 1), VOCAB, dtype=torch.long, device=tokens.device)
        inp = self.tok_emb(torch.cat([bos, tokens[:, :-1]], dim=1))
        out, _ = self.ar(inp, h0.contiguous())
        return self.ar_out(out)

    @torch.no_grad()
    def act(self, obs: torch.Tensor):
        h = self.enc(obs.unsqueeze(0))
        hd = torch.distributions.Categorical(logits=self.host_head(h))
        host = hd.sample()
        td = torch.distributions.Categorical(
            logits=self.tool_head(torch.cat([h, self.host_emb(host)], -1)))
        tool = td.sample()

        ctx = torch.cat([h, self.host_emb(host), self.tool_emb(tool)], -1)
        hs = torch.tanh(self.ar_in(ctx)).unsqueeze(0).contiguous()
        cur = torch.full((1, 1), VOCAB, dtype=torch.long)
        toks, lps = [], []
        for _ in range(SEQ_LEN):
            out, hs = self.ar(self.tok_emb(cur), hs)
            d = torch.distributions.Categorical(logits=self.ar_out(out[:, -1]))
            t = d.sample()
            toks.append(t); lps.append(d.log_prob(t))
            cur = t.unsqueeze(0)
        tokens = torch.cat(toks)
        return dict(host=int(host), tool=int(tool), tokens=tokens,
                    logp_crla=float(hd.log_prob(host) + td.log_prob(tool)),
                    logp_tokens=torch.cat(lps).detach(),
                    value=float(self.value_head(h).squeeze()))

    def evaluate(self, obs: torch.Tensor, action):
        from ppo.factored import FactoredLogProbs
        h = self.enc(obs)
        hd = torch.distributions.Categorical(logits=self.host_head(h))
        td = torch.distributions.Categorical(
            logits=self.tool_head(torch.cat([h, self.host_emb(action.host)], -1)))
        logits = self._ar_logits(h, action.host, action.tool, action.tokens)
        dist = torch.distributions.Categorical(logits=logits)
        lp_tok = dist.log_prob(action.tokens) * action.token_mask
        return FactoredLogProbs(
            logp_host=hd.log_prob(action.host),
            logp_tool=td.log_prob(action.tool),
            logp_tokens=lp_tok,
            entropy_crla=hd.entropy() + td.entropy(),
            entropy_tokens=(dist.entropy() * action.token_mask).sum(-1),
            value=self.value_head(h).squeeze(-1),
        )
