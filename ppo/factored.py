"""The factored action space: a CRLA discrete choice plus an autoregressive token sequence.

The paper's objective (Section 3.2) is

    log pi(a|o) = log pi_CRLA(a_net|o) + sum_t log pi_AR(a_t | o, a_net, a_<t)

so ONE scalar step-reward must credit both a discrete (host, tool) decision and a variable-length
token sequence. That is the single riskiest piece of this reproduction, which is why it is
validated on a toy with a known analytic optimum before Qwen is involved.

Two PPO ratio treatments are provided because the faithful reading and the numerically stable
one differ:

  joint      one ratio on the summed joint log-prob. Literally the paper's equation. The ratio
             is exp of a sum over all generated tokens, so its variance grows with sequence
             length and it can explode.
  per_token  RLHF-standard. The CRLA choice gets its own ratio and each token gets its own,
             with the step advantage broadcast across them. Far lower variance.

`tests/test_ppo_toy.py` decides between them empirically rather than by assertion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

RatioMode = Literal["joint", "per_token"]


@dataclass
class FactoredAction:
    """One joint action: a (host, tool) pair and the token sequence it conditioned.

    For a real language-model policy the generated tokens cannot be scored in isolation: their
    log-probs depend on the prompt, which itself depends on the CRLA (host, tool) choice. So a
    real rollout also carries the full prompt+generation sequence and a mask marking which
    positions were generated. The toy policy leaves these None.
    """
    host: torch.Tensor          # (B,) long
    tool: torch.Tensor          # (B,) long
    tokens: torch.Tensor        # (B, T) long
    token_mask: torch.Tensor    # (B, T) bool - True where a real token was generated
    seq: torch.Tensor | None = None        # (B, L) prompt + generated ids
    attn_mask: torch.Tensor | None = None  # (B, L) bool
    gen_mask: torch.Tensor | None = None   # (B, L) bool - True at generated positions


@dataclass
class FactoredLogProbs:
    """Log-probs and diagnostics for a factored action under some policy."""
    logp_host: torch.Tensor     # (B,)
    logp_tool: torch.Tensor     # (B,)
    logp_tokens: torch.Tensor   # (B, T) per-token, already masked to 0 where padded
    entropy_crla: torch.Tensor  # (B,)
    entropy_tokens: torch.Tensor  # (B,)
    value: torch.Tensor         # (B,)

    @property
    def logp_crla(self) -> torch.Tensor:
        return self.logp_host + self.logp_tool

    @property
    def logp_joint(self) -> torch.Tensor:
        """log pi(a|o) exactly as the paper writes it."""
        return self.logp_crla + self.logp_tokens.sum(-1)


def policy_surrogate(
    new: FactoredLogProbs,
    old_logp_crla: torch.Tensor,
    old_logp_tokens: torch.Tensor,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
    clip_eps: float = 0.2,
    mode: RatioMode = "per_token",
    n_samples_total: int | None = None,
    n_tokens_total: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped PPO surrogate over the factored action. Returns (loss, diagnostics).

    `advantages` is ONE scalar per step. In per_token mode it is broadcast across the CRLA
    term and every generated token; in joint mode it multiplies a single joint ratio.

    `n_samples_total` / `n_tokens_total` are the denominators for the WHOLE minibatch. Under
    gradient accumulation the two terms have different natural denominators -- the CRLA term is
    per-sample, the token term is per-token -- so a single `len(sub)/len(idx)` scale factor
    cannot make accumulated microbatches equal one large batch. With two commands of length 10
    and 100, a uniform scale gives each short-command token 1/20 of the gradient and each
    long-command token 1/200, instead of 1/110 each: that changes gradient DIRECTION, not just
    magnitude. Passing the true totals fixes both terms.
    """
    adv = advantages.detach()
    stats: dict[str, float] = {}

    if mode == "joint":
        old_joint = old_logp_crla + (old_logp_tokens * token_mask).sum(-1)
        new_joint = new.logp_crla + (new.logp_tokens * token_mask).sum(-1)
        log_ratio = new_joint - old_joint
        # exp() of a SUM over tokens overflows fast: 100 tokens moving from -2 to -1 gives
        # exp(100) = inf. The clipped objective still reports a finite loss while backward
        # produces NaN, which grad-norm clipping cannot catch. Clamp before exponentiating.
        ratio = log_ratio.clamp(-20.0, 20.0).exp()
        loss = -torch.min(ratio * adv,
                          ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv).mean()
        clipfrac = ((ratio - 1.0).abs() > clip_eps).float().mean()
        stats["ratio_mean"] = ratio.mean().item()
        stats["ratio_max"] = ratio.max().item()

    else:  # per_token
        # CRLA term: one ratio for the discrete decision.
        lr_crla = new.logp_crla - old_logp_crla
        r_crla = lr_crla.exp()
        samp_denom = float(n_samples_total) if n_samples_total else float(adv.shape[0])
        loss_crla = -torch.min(r_crla * adv,
                               r_crla.clamp(1 - clip_eps, 1 + clip_eps) * adv).sum() / samp_denom

        # Token term: one ratio per generated token, advantage broadcast.
        lr_tok = (new.logp_tokens - old_logp_tokens) * token_mask
        r_tok = lr_tok.exp() * token_mask
        adv_b = adv.unsqueeze(-1).expand_as(r_tok)
        unclipped = r_tok * adv_b
        clipped = r_tok.clamp(1 - clip_eps, 1 + clip_eps) * adv_b
        ntok = token_mask.sum().clamp(min=1)
        tok_denom = float(n_tokens_total) if n_tokens_total else float(ntok)
        loss_tok = -(torch.min(unclipped, clipped) * token_mask).sum() / tok_denom

        loss = loss_crla + loss_tok
        # KL for diagnostics and early stopping is PER-DECISION, not the summed joint ratio.
        # Summing token log-ratios makes the statistic scale with command length, so a 40-token
        # command reports ~40x the drift of a 1-token one and any fixed target_kl fires on
        # every update regardless of actual policy movement. The paper reports KL that "never
        # approaches the target-KL early-stopping threshold", which a summed statistic could
        # not do. Average the token term instead, and average it with the CRLA term.
        tok_mean = (lr_tok * token_mask).sum() / ntok
        log_ratio = torch.stack([lr_crla.mean(), tok_mean])
        ratio = r_crla
        clipfrac = (((r_crla - 1.0).abs() > clip_eps).float().mean()
                    + (((r_tok - 1.0).abs() > clip_eps).float() * token_mask).sum() / ntok) / 2
        stats["ratio_crla_mean"] = r_crla.mean().item()
        stats["loss_crla"] = loss_crla.item()
        stats["loss_tokens"] = loss_tok.item()

    # Schulman's low-variance KL estimator. In joint mode this is the joint log-ratio; in
    # per_token mode it is the mean of the CRLA and per-token means (see above).
    with torch.no_grad():
        approx_kl = ((log_ratio.exp() - 1) - log_ratio).mean().clamp(min=0)
    stats["approx_kl"] = approx_kl.item()
    stats["clipfrac"] = clipfrac.item()
    return loss, stats


def value_loss(new_value: torch.Tensor, old_value: torch.Tensor,
               returns: torch.Tensor, clip_eps: float | None = 0.2) -> torch.Tensor:
    """Optionally value-clipped MSE, matching common PPO implementations."""
    if clip_eps is None:
        return 0.5 * (new_value - returns).pow(2).mean()
    clipped = old_value + (new_value - old_value).clamp(-clip_eps, clip_eps)
    return 0.5 * torch.max((new_value - returns).pow(2),
                           (clipped - returns).pow(2)).mean()
