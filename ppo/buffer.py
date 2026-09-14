"""Rollout storage and GAE for the factored action space."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Rollout:
    obs: torch.Tensor           # (N, obs_dim)
    host: torch.Tensor          # (N,)
    tool: torch.Tensor          # (N,)
    tokens: torch.Tensor        # (N, T)
    token_mask: torch.Tensor    # (N, T)
    logp_crla: torch.Tensor     # (N,)
    logp_tokens: torch.Tensor   # (N, T)
    value: torch.Tensor         # (N,)
    reward: torch.Tensor        # (N,)
    done: torch.Tensor          # (N,) 1.0 at episode end
    advantage: torch.Tensor | None = None
    ret: torch.Tensor | None = None
    seq: torch.Tensor | None = None        # (N, L) prompt + generated ids, for an LM policy
    attn_mask: torch.Tensor | None = None  # (N, L)
    gen_mask: torch.Tensor | None = None   # (N, L)

    def __len__(self) -> int:
        return self.obs.shape[0]


class RolloutBuffer:
    def __init__(self):
        self._rows: list[dict] = []

    def add(self, **kw) -> None:
        self._rows.append(kw)

    def __len__(self) -> int:
        return len(self._rows)

    def build(self, pad_token: int = 0) -> Rollout:
        n = len(self._rows)
        assert n, "empty rollout buffer"
        T = max(r["tokens"].numel() for r in self._rows)

        tokens = torch.full((n, T), pad_token, dtype=torch.long)
        mask = torch.zeros((n, T), dtype=torch.bool)
        logp_tok = torch.zeros((n, T), dtype=torch.float32)
        for i, r in enumerate(self._rows):
            t = r["tokens"].numel()
            tokens[i, :t] = r["tokens"].view(-1)
            mask[i, :t] = True
            logp_tok[i, :t] = r["logp_tokens"].view(-1).float()

        # Optional LM sequence context (right-padded), present only for a real policy.
        # LEFT padding, deliberately: every sequence is prompt-then-generation, so left padding
        # makes the generated span a true SUFFIX for every row. That lets the scorer ask the
        # model for `logits_to_keep` tail positions instead of computing the 248320-wide lm_head
        # over the whole ~750-token prompt, which is the difference between ~7.7 GiB per sample
        # and a fraction of it. Right padding would break the suffix property.
        seq = attn = gen = None
        if "seq" in self._rows[0]:
            L = max(r["seq"].numel() for r in self._rows)
            seq = torch.full((n, L), pad_token, dtype=torch.long)
            attn = torch.zeros((n, L), dtype=torch.bool)
            gen = torch.zeros((n, L), dtype=torch.bool)
            for i, r in enumerate(self._rows):
                l = r["seq"].numel()
                seq[i, L - l:] = r["seq"].view(-1)
                attn[i, L - l:] = True
                gen[i, L - l:] = r["gen_mask"].view(-1)

        stack = lambda k, dt: torch.tensor([r[k] for r in self._rows], dtype=dt)
        return Rollout(
            seq=seq, attn_mask=attn, gen_mask=gen,
            obs=torch.stack([r["obs"] for r in self._rows]).float(),
            host=stack("host", torch.long), tool=stack("tool", torch.long),
            tokens=tokens, token_mask=mask,
            logp_crla=stack("logp_crla", torch.float32),
            logp_tokens=logp_tok,
            value=stack("value", torch.float32),
            reward=stack("reward", torch.float32),
            done=stack("done", torch.float32),
        )

    def clear(self) -> None:
        self._rows.clear()


def compute_gae(roll: Rollout, gamma: float = 0.99, lam: float = 0.95,
                last_value: float = 0.0) -> Rollout:
    """Generalized advantage estimation over a flat, episode-delimited rollout.

    `gamma` MUST match the reward contract's gamma: Ng et al. policy invariance for the PBRS
    term only holds when the shaping discount and the RL discount are the same.
    """
    n = len(roll)
    adv = torch.zeros(n, dtype=torch.float32)
    gae = 0.0
    next_value = last_value
    for t in reversed(range(n)):
        nonterminal = 1.0 - roll.done[t].item()
        delta = roll.reward[t].item() + gamma * next_value * nonterminal - roll.value[t].item()
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
        next_value = roll.value[t].item()
    roll.advantage = adv
    roll.ret = adv + roll.value
    return roll


def normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Standardise advantages, safely for tiny rollouts.

    torch.std() applies Bessel's correction by default, so a SINGLE transition yields NaN --
    and adding epsilon does not repair a NaN. A one-element rollout also has nothing to
    standardise against, so it is left alone.
    """
    if x.numel() < 2:
        return x - x.mean()
    return (x - x.mean()) / (x.std(correction=0) + eps)
