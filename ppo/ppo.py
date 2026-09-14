"""PPO over the factored (CRLA + autoregressive) action space.

Deliberately small and framework-free. No RLHF library models a factored action where one
scalar reward must credit a discrete head and a token sequence simultaneously, which is the
whole point of the paper's contribution.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ppo.buffer import Rollout, normalize
from ppo.factored import FactoredAction, RatioMode, policy_surrogate, value_loss


@dataclass
class PPOConfig:
    lr: float = 3e-5
    clip_eps: float = 0.2
    value_clip_eps: float | None = 0.2
    epochs: int = 4
    minibatch_size: int = 16
    gamma: float = 0.99          # MUST equal the reward contract's gamma (PBRS invariance)
    gae_lambda: float = 0.95
    value_coef: float = 0.5
    entropy_coef_crla: float = 0.01   # CRLA heads have no reference policy, so entropy not KL
    entropy_coef_tokens: float = 0.0
    kl_coef: float = 0.0              # optional explicit KL-to-reference penalty on LM tokens
    max_grad_norm: float = 1.0
    target_kl: float | None = 0.02    # paper confirms early stopping exists, not its value
    ratio_mode: RatioMode = "per_token"
    normalize_advantages: bool = True


@dataclass
class UpdateStats:
    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy: float = 0.0
    approx_kl: float = 0.0
    clipfrac: float = 0.0
    epochs_run: int = 0
    early_stopped: bool = False
    extra: dict = field(default_factory=dict)


class PPO:
    """`policy` must expose evaluate(obs, action) -> FactoredLogProbs and .parameters()."""

    def __init__(self, policy, config: PPOConfig | None = None, optimizer=None):
        self.policy = policy
        self.cfg = config or PPOConfig()
        self.opt = optimizer or torch.optim.AdamW(
            [p for p in policy.parameters() if p.requires_grad], lr=self.cfg.lr)

    def update(self, roll: Rollout) -> UpdateStats:
        cfg = self.cfg
        assert roll.advantage is not None, "call compute_gae() before update()"
        n = len(roll)
        adv = normalize(roll.advantage) if cfg.normalize_advantages else roll.advantage

        st = UpdateStats()
        acc: dict[str, list[float]] = {k: [] for k in
                                       ("policy_loss", "value_loss", "entropy",
                                        "approx_kl", "clipfrac")}
        for epoch in range(cfg.epochs):
            perm = torch.randperm(n)
            epoch_kls: list[float] = []
            for start in range(0, n, cfg.minibatch_size):
                idx = perm[start:start + cfg.minibatch_size]
                action = FactoredAction(
                    host=roll.host[idx], tool=roll.tool[idx],
                    tokens=roll.tokens[idx], token_mask=roll.token_mask[idx],
                    seq=None if roll.seq is None else roll.seq[idx],
                    attn_mask=None if roll.attn_mask is None else roll.attn_mask[idx],
                    gen_mask=None if roll.gen_mask is None else roll.gen_mask[idx])
                new = self.policy.evaluate(roll.obs[idx], action)

                p_loss, pstats = policy_surrogate(
                    new, roll.logp_crla[idx], roll.logp_tokens[idx], adv[idx],
                    roll.token_mask[idx], clip_eps=cfg.clip_eps, mode=cfg.ratio_mode)
                v_loss = value_loss(new.value, roll.value[idx], roll.ret[idx],
                                    cfg.value_clip_eps)
                ent_crla = new.entropy_crla.mean()
                ent_tok = new.entropy_tokens.mean()

                loss = (p_loss
                        + cfg.value_coef * v_loss
                        - cfg.entropy_coef_crla * ent_crla
                        - cfg.entropy_coef_tokens * ent_tok)

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.policy.parameters() if p.requires_grad],
                    cfg.max_grad_norm)
                self.opt.step()

                acc["policy_loss"].append(p_loss.item())
                acc["value_loss"].append(v_loss.item())
                acc["entropy"].append(ent_crla.item())
                acc["approx_kl"].append(pstats["approx_kl"])
                acc["clipfrac"].append(pstats["clipfrac"])
                epoch_kls.append(pstats["approx_kl"])

            st.epochs_run = epoch + 1
            if cfg.target_kl is not None and epoch_kls:
                if sum(epoch_kls) / len(epoch_kls) > cfg.target_kl:
                    st.early_stopped = True
                    break

        mean = lambda k: sum(acc[k]) / max(len(acc[k]), 1)
        st.policy_loss, st.value_loss = mean("policy_loss"), mean("value_loss")
        st.entropy, st.approx_kl = mean("entropy"), mean("approx_kl")
        st.clipfrac = mean("clipfrac")
        return st
