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
    log_reference_kl: bool = True     # Figure 7's "mean KL to the reference policy"
    ratio_mode: RatioMode = "per_token"
    normalize_advantages: bool = True
    recompute_old_logprobs: bool = True
    shuffle_minibatches: bool = False
    grad_accum_microbatch: int | None = None


@dataclass
class UpdateStats:
    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy: float = 0.0
    approx_kl: float = 0.0
    ref_kl: float = 0.0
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

    def _partition(self, n: int, shuffle: bool) -> list[torch.Tensor]:
        """Fixed sequential minibatches unless explicitly shuffled.

        Keeping the partition fixed keeps batch COMPOSITION fixed, which keeps the bf16
        numerics of the batched forward consistent between the old-log-prob pass and every
        epoch. Reshuffling silently reintroduces the ratio noise the recompute removes.
        """
        order = torch.randperm(n) if shuffle else torch.arange(n)
        mb = self.cfg.minibatch_size
        return [order[i:i + mb] for i in range(0, n, mb)]

    def _action(self, roll: Rollout, idx: torch.Tensor) -> FactoredAction:
        return FactoredAction(
            host=roll.host[idx], tool=roll.tool[idx],
            tokens=roll.tokens[idx], token_mask=roll.token_mask[idx],
            seq=None if roll.seq is None else roll.seq[idx],
            attn_mask=None if roll.attn_mask is None else roll.attn_mask[idx],
            gen_mask=None if roll.gen_mask is None else roll.gen_mask[idx])

    def update(self, roll: Rollout) -> UpdateStats:
        cfg = self.cfg
        assert roll.advantage is not None, "call compute_gae() before update()"
        n = len(roll)
        adv = normalize(roll.advantage) if cfg.normalize_advantages else roll.advantage

        # Batch-composition sensitivity: Qwen3.5's chunked gated-delta-rule attention returns
        # log-probs that differ by ~0.1-0.18 between a single-sample forward and a batched one,
        # purely from bf16 reduction order. Rollout-time log-probs are computed one sample at a
        # time, so using them as PPO's "old" would give an epoch-0 ratio near exp(0.18)=1.20 --
        # outside the clip range before any learning has happened. Recomputing them through the
        # SAME batched code path and the SAME fixed partition makes the epoch-0 ratio exactly 1.
        batches = self._partition(n, shuffle=False)
        if cfg.recompute_old_logprobs:
            with torch.no_grad():
                micro0 = cfg.grad_accum_microbatch or cfg.minibatch_size
                recompute_batches = [torch.arange(i, min(i + micro0, n))
                                     for i in range(0, n, micro0)]
                for idx in recompute_batches:
                    new_lp = self.policy.evaluate(roll.obs[idx], self._action(roll, idx))
                    roll.logp_crla[idx] = new_lp.logp_crla.detach().float().cpu()
                    lp = new_lp.logp_tokens.detach().float().cpu()
                    w = min(lp.shape[1], roll.logp_tokens.shape[1])
                    roll.logp_tokens[idx, :w] = lp[:, :w]

        st = UpdateStats()
        acc: dict[str, list[float]] = {k: [] for k in
                                       ("policy_loss", "value_loss", "entropy",
                                        "approx_kl", "clipfrac", "ref_kl")}
        for epoch in range(cfg.epochs):
            epoch_batches = (self._partition(n, shuffle=True)
                             if cfg.shuffle_minibatches else batches)
            epoch_kls: list[float] = []
            for idx in epoch_batches:
                self.opt.zero_grad(set_to_none=True)
                micro = cfg.grad_accum_microbatch or len(idx)
                chunks = [idx[i:i + micro] for i in range(0, len(idx), micro)]
                mb_stats = {"policy_loss": [], "value_loss": [], "entropy": [],
                            "approx_kl": [], "clipfrac": [], "ref_kl": []}

                for sub in chunks:
                    new = self.policy.evaluate(roll.obs[sub], self._action(roll, sub))
                    # The rollout lives on CPU (whole episodes); the policy lives on its GPU.
                    dev = new.logp_host.device
                    to = lambda t: t.to(dev)

                    p_loss, pstats = policy_surrogate(
                        new, to(roll.logp_crla[sub]), to(roll.logp_tokens[sub]), to(adv[sub]),
                        to(roll.token_mask[sub]), clip_eps=cfg.clip_eps, mode=cfg.ratio_mode)
                    v_loss = value_loss(new.value, to(roll.value[sub]), to(roll.ret[sub]),
                                        cfg.value_clip_eps)
                    ent_crla = new.entropy_crla.mean()
                    ent_tok = new.entropy_tokens.mean()

                    # KL to the FROZEN reference (LoRA disabled). This is what the paper's
                    # Figure 7 plots as "mean KL to the reference policy" -- a different
                    # quantity from approx_kl, which measures drift from the rollout policy
                    # within this update. Computed on LM tokens only: the CRLA and value heads
                    # are freshly initialised and have no reference to diverge from.
                    ref_kl_t = torch.zeros((), device=dev)
                    if cfg.log_reference_kl and getattr(self.policy, "lm", None) is not None:
                        ref_lp = self.policy.reference_logp(self._action(roll, sub))
                        mask = to(roll.token_mask[sub])
                        ntok = mask.sum().clamp(min=1)
                        ref_kl_t = (((new.logp_tokens - ref_lp) * mask).sum() / ntok)

                    loss = (p_loss
                            + cfg.value_coef * v_loss
                            - cfg.entropy_coef_crla * ent_crla
                            - cfg.entropy_coef_tokens * ent_tok
                            + cfg.kl_coef * ref_kl_t)
                    # Weight by share of the minibatch so accumulation equals one big batch.
                    (loss * (len(sub) / len(idx))).backward()

                    mb_stats["policy_loss"].append(p_loss.item())
                    mb_stats["value_loss"].append(v_loss.item())
                    mb_stats["entropy"].append(ent_crla.item())
                    mb_stats["approx_kl"].append(pstats["approx_kl"])
                    mb_stats["clipfrac"].append(pstats["clipfrac"])
                    mb_stats["ref_kl"].append(float(ref_kl_t.detach()))
                    del new, loss, p_loss, v_loss

                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.policy.parameters() if p.requires_grad],
                    cfg.max_grad_norm)
                self.opt.step()

                for k, v in mb_stats.items():
                    acc[k].append(sum(v) / max(len(v), 1))
                epoch_kls.append(acc["approx_kl"][-1])

            st.epochs_run = epoch + 1
            if cfg.target_kl is not None and epoch_kls:
                if sum(epoch_kls) / len(epoch_kls) > cfg.target_kl:
                    st.early_stopped = True
                    break

        mean = lambda k: sum(acc[k]) / max(len(acc[k]), 1)
        st.policy_loss, st.value_loss = mean("policy_loss"), mean("value_loss")
        st.entropy, st.approx_kl = mean("entropy"), mean("approx_kl")
        st.clipfrac, st.ref_kl = mean("clipfrac"), mean("ref_kl")
        return st
