# Task: adversarial correctness review of a hand-rolled PPO implementation

You are the VERIFICATION reviewer. Find BUGS. Do not rewrite the code; report defects with
file:line, the concrete failure they cause, and the minimal fix. Rank by severity. If you
believe something is correct, say so briefly and move on -- spend your effort on what is wrong.

## Context
We are reproducing Wu & Ho (CS224R), `paper/cs224r_paper.txt`. Design spec (including a large
addendum of MEASURED findings) is at
`docs/superpowers/specs/2026-09-14-adversarial-rl-cyber-range-design.md` -- read the addendum,
it explains several non-obvious choices.

The paper's objective factorises one scalar step reward across a discrete CRLA (host, tool)
choice and an autoregressive token sequence:

    log pi(a|o) = log pi_CRLA(a_net|o) + sum_t log pi_AR(a_t | o, a_net, a_<t)

## Files to review (in priority order)
1. `ppo/factored.py`   -- the clipped surrogate over the factored action, both ratio modes
2. `ppo/ppo.py`        -- update loop, old-logprob recompute, gradient accumulation, early stop
3. `ppo/buffer.py`     -- rollout storage, LEFT padding, GAE
4. `agents/policy.py`  -- `act()`, `evaluate()`, `_score_tokens()`, reference policy
5. `ppo/rollout.py`    -- concurrent red/blue episode loop
6. `rewards/contract.py` -- reward arithmetic (already reviewed once; re-check integration)

## Specific things to check hard
- **Advantage broadcasting.** In `per_token` mode one scalar advantage is applied to the CRLA
  ratio AND to every generated token. Is the relative weighting between the discrete head and
  the token sequence sane, or does a long command drown out the CRLA gradient (or vice versa)?
  Note `loss_tok` divides by total token count while `loss_crla` divides by batch size.
- **Gradient accumulation correctness.** Losses are scaled by `len(sub)/len(idx)`. Is that the
  right weight given that `loss_tok` is already normalised by TOKEN count, not sample count?
  A microbatch with long commands and one with short commands are not interchangeable.
- **The old-logprob recompute.** It overwrites `roll.logp_crla` / `roll.logp_tokens` in place
  before the epochs. Does anything else depend on the original rollout-time values? Is the
  width clamping (`w = min(...)`) correct, given LEFT padding?
- **LEFT padding and `logits_to_keep`.** `_score_tokens` computes
  `keep = gen.sum(-1).max() + 1` then slices `seq[:, -keep:]`. With left padding and RAGGED
  generation lengths, does the per-row alignment actually hold? Consider a batch where row A
  generated 10 tokens and row B generated 100.
- **The scatter-back loop** in `_score_tokens` builds an `order` tensor per batch row. Verify
  it maps generated positions to columns 0..n-1 correctly for ragged rows.
- **GAE across episode boundaries.** `compute_gae` walks a flat array using `done` flags.
  `train/train.py::_concat` concatenates per-episode rollouts AFTER each has had GAE computed.
  Is that correct, or is GAE being computed on the wrong boundaries?
- **Entropy for masked CRLA distributions.** `agents/crla.py` masks illegal tools with
  `torch.finfo.min`. Does `Categorical.entropy()` behave correctly, or can it produce NaN?
- **Value head.** It sits on the CRLA trunk and sees only the structured observation, never the
  command. Is that defensible for a critic whose returns depend on the generated command?
- **Reference policy.** `reference_logp()` uses `disable_adapter()`. It is currently computed
  but is `kl_coef` actually wired into the loss? If not, say so plainly.
- **Zero-sum coupling.** `rewards/contract.py` gives blue `-env_red` plus its own intrinsic.
  Check against the paper's Table 1 and its statement that rewards were softened away from
  exact zero-sum.

## Output
A markdown report: `## CRITICAL`, `## MAJOR`, `## MINOR`, `## CORRECT (brief)`. For each defect
give file:line, the failure it causes in training, and the minimal fix. Be concrete and
skeptical; a plausible-looking training curve is not evidence of correctness.
