# Reproduction: Adversarial RL for small LLM cyber agents

A from-scratch local reproduction of Wu & Ho, *"Augmenting Cybersecurity Capabilities with
Adversarial RL and Autoregressive Action Parameterization in Small LLMs"* (Stanford CS224R).
Paper: `paper/cs224r_paper.pdf`.

Everything runs locally on 2x NVIDIA L40. No cloud.

## What this is

Red-team and blue-team agents are trained with PPO in a containerized cyber range where they
issue **real shell commands against live vulnerable services**. Each agent is a
**Qwen3.5-9B** language model (LoRA) paired with a **CRLA** hierarchical policy that selects a
target host and a tool class; the language model turns that choice into a concrete command.
Both are trained jointly under one PPO objective:

```
log pi(a|o) = log pi_CRLA(a_net|o) + sum_t log pi_AR(a_t | o, a_net, a_<t)
```

## Quick start

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install -e .                      # or: uv pip install torch transformers peft ...

# bring up the cyber range (internal network, NO published ports) and snapshot it
python -c "from env.replicas import RangeReplica; r=RangeReplica(0); r.up(); r.snapshot()"

# verify the range is actually exploitable before training anything
pytest tests/test_exploit_chain.py -q

# frozen baseline, then adversarial RL
PYTHONPATH=. python train/train.py --frozen --updates 16 --episodes-per-update 8 \
    --run-name baseline_seed0
PYTHONPATH=. python train/train.py          --updates 16 --episodes-per-update 8 \
    --run-name rl_seed0

# regenerate the paper's tables and figures from the logs
PYTHONPATH=. python eval/tables.py  --baseline runs/baseline_seed0/episodes.jsonl \
                                    --rl runs/rl_seed0/episodes.jsonl
PYTHONPATH=. python eval/figures.py --rl runs/rl_seed0/episodes.jsonl \
                                    --baseline runs/baseline_seed0/episodes.jsonl \
                                    --diagnostics runs/rl_seed0/ppo_diagnostics.jsonl
```

## The judge (pluggable, OpenAI- or Anthropic-compatible)

The LLM judge supplies the potential-based shaping term. It works against **either** an
OpenAI-compatible or an Anthropic-compatible endpoint, with your own base URL, model and key:

```yaml
# configs/judge.yaml
backend: openai              # or: anthropic
base_url: https://api.minimax.io/v1        # anthropic: https://api.minimax.io/anthropic
model: MiniMax-M3
api_key_env: [MINIMAX_API_KEY_2, MINIMAX_API_KEY]
```

Keys are read from environment variables (or a dotenv file named by `$ENV_FILE`) at runtime and
are never inlined or logged. The client caches by observation hash, rotates credentials on HTTP
429, and degrades to the last-known potential rather than stalling training.

```bash
python scripts/judge_smoke.py                       # live check, skips cleanly with no key
PYTHONPATH=. python train/train.py --judge-beta 1.0 # enable judge shaping
```

Note: the judge is **not** on the critical path for the headline numbers. Appendix A.1's
arithmetic is fully explained by the static rung ladder, and Appendix C describes the *2B* run
as the one "with an LLM-judge reward", so the headline run uses `judge_beta=0` (rules-only,
declared as such).

## Safety

The range is deliberately vulnerable and is confined accordingly:

- one Docker network with `internal: true` and **zero published ports** — targets are
  unreachable from the host and the internet. `assert_no_published_ports()` runs on every
  bring-up and is also a test.
- flags are **random per-build secrets**; a rung credits only when the true secret appears in
  agent output, never on a file path. This is the paper's anti-reward-hacking measure.
- the bridge filters destructive and out-of-scope commands before execution, with the policy
  recorded into every run log.

## Layout

| path | what |
|---|---|
| `range/` | the cyber range: 4 vulnerable hosts + red and blue control containers |
| `bridge/` | separate process: command filter, executor, probe suite, detectors |
| `env/` | gym-like `RangeEnv`, replica management, snapshot reset |
| `agents/` | Qwen+LoRA policy, CRLA cascade, prompts, command extraction |
| `ppo/` | factored-action PPO, rollout buffer, GAE, concurrent red/blue rollout |
| `rewards/` | the reward contract and the pluggable judge client |
| `eval/` | metrics, Tables 3-4, Figures 3-7 |
| `verify/` | independent verification reports |
| `docs/superpowers/specs/` | the design spec **plus an addendum of measured findings** |

## Read this before comparing numbers

`docs/superpowers/specs/2026-09-14-adversarial-rl-cyber-range-design.md` documents, with
evidence, where this reproduction departs from the paper and why. The load-bearing ones:

1. **The reward arithmetic in the paper is underdetermined.** Two materially different models
   reproduce all eleven of Appendix A.1's per-step rewards to the printed precision. Both are
   implemented behind `env_mode`, and every reward component is logged unrounded so either can
   be re-derived from logs without re-running.
2. **Reasoning mode is OFF, by measurement.** Qwen3.5 is a reasoning model; with thinking on,
   68.8% of generations still truncate mid-thought at a 1024-token budget, at 58 s/command.
3. **The headline metric is clean EXECUTION, not parse rate** — Figure 5's own definition.
   The frozen model parses ~100% of the time but executes cleanly far less often.
4. **`per_token` PPO ratios, not the paper's single joint ratio.** Measured: the joint ratio
   clips 13% of samples at 50 tokens from sampling noise alone.
5. **Table 4 contradicts Appendix A.1.** Capture count and rung advancement are different
   metrics; both are logged, and the table generator states which convention it used.

## Tests

```bash
pytest -q -m "not slow"    # fast suite
pytest -q                  # includes the PPO toy-convergence acceptance tests
```

`tests/test_reward_appendix_a1.py` replays the paper's own annotated trajectory against the
reward contract and is the strongest fidelity check available.

## Reproducing the paper's reward-landscape experiments

Section 5.2 and Section 6.1 are built on reward ablations, and they are the paper's central
interpretive claim ("success hinges on careful reward design"). Each is a flag:

```bash
# the local optimum the paper escaped: a one-time credential-leak bonus makes the attacker
# leak credentials and stop, because the leak alone is a satisfying payoff
python train/train.py --credential-leak-bonus 2.0 --run-name ablate_leakbonus

# the reward-hacking trap: a large validity bonus makes port scanning profitable
python train/train.py --r-valid 0.5 --r-repeat-recon 0.0 --run-name ablate_recontrap

# state-only rewards, which cannot depend on which command produced the transition
python train/train.py --state-only --run-name ablate_stateonly

# the paper's literal joint objective instead of per-token ratios (spec addendum A5)
python train/train.py --ratio-mode joint --run-name ablate_jointratio

# the literal Table 1 reading of the environmental reward (spec section 5.2)
python train/train.py --env-mode difference --run-name ablate_difference
```

Defaults reproduce the paper's FINAL configuration: no credential-leak bonus, `r_valid=0.15`,
`r_repeat_recon=-0.80`, state-action rewards, per-token ratios.

## Checkpoints

Training writes a LoRA adapter plus the CRLA/value heads every 4 updates. Both halves are
needed — the adapter alone has no host/tool policy, the heads alone have no command generator.

```bash
# evaluate a checkpoint without retraining
PYTHONPATH=. python eval/evaluate_checkpoint.py --checkpoint runs/rl_seed0/ckpt_u16 --episodes 32

# resume training from one
PYTHONPATH=. python train/train.py --init-from runs/rl_seed0/ckpt_u16 --run-name rl_seed0_more
```

## Known gaps

- **Figures 1–2** are architecture diagrams, not generated artifacts.
- **Appendix C / Figure 8 (Qwen3.5-2B ablation)** is not reproduced. `--model Qwen/Qwen3.5-2B`
  will run, but the 2B weights are not cached locally and there is no plotter for Figure 8's
  specific statistic (mean reward rising while kill-chain progress stalls). Declared out of
  scope; see the spec, Phase 7.
- **Multi-seed aggregation.** `--seed` and `--run-name` support multiple runs, but `eval/` has
  no cross-run aggregation or error bars. The paper is single-run per configuration, so this
  matches it rather than improving on it.
