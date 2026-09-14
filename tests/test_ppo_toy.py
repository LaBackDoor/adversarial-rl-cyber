"""Phase 1 acceptance (spec section 9): PPO must learn a KNOWN analytic optimum.

Kill criterion: if the toy agent cannot learn the analytic optimum, or the CRLA-head gradients
vanish or explode relative to the token gradients, the credit-assignment design is wrong and
must be redesigned BEFORE Qwen is involved.
"""
import statistics

import pytest
import torch

from tests.toy import MAX_REWARD, ToyEnv, ToyPolicy
from tests.toy_train import greedy_eval, train_toy

CHANCE = 1 / 4 + 1 / 6 + 3 * (1 / 8)   # 0.792: random host, random tool, random tokens


def test_random_policy_scores_chance():
    """Calibrates the toy: without learning, reward must sit at the analytic chance level."""
    torch.manual_seed(0)
    env, policy = ToyEnv(0), ToyPolicy()
    rs = []
    for _ in range(600):
        obs = env.reset()
        a = policy.act(obs)
        rs.append(env.step(a["host"], a["tool"], a["tokens"]))
    assert statistics.mean(rs) == pytest.approx(CHANCE, abs=0.25)


@pytest.mark.slow
def test_ppo_learns_the_analytic_optimum():
    """The decisive test. Must beat chance by a wide margin and approach the optimum."""
    curve, diag, policy = train_toy("per_token", updates=150, episodes=64, seed=0)
    final = statistics.mean(curve[-5:])
    greedy = greedy_eval(policy)
    assert final > 3.5 * CHANCE, f"barely above chance: {final:.3f} vs chance {CHANCE:.3f}"
    assert greedy > 0.85 * MAX_REWARD, f"greedy {greedy:.3f} of max {MAX_REWARD}"
    assert curve[-1] > curve[0] + 2.0, "no learning progression"


@pytest.mark.slow
def test_training_is_stable_no_kl_explosion():
    """The paper's dominant failure mode is policy collapse. KL must stay bounded."""
    _, diag, _ = train_toy("per_token", updates=100, episodes=64, seed=1)
    kls = [d.approx_kl for d in diag]
    assert max(kls) < 1.0, f"KL exploded to {max(kls):.3f}"
    assert all(d.value_loss == d.value_loss for d in diag), "NaN in value loss"


@pytest.mark.slow
def test_both_heads_actually_learn_not_just_one():
    """Guards the real risk: the CRLA head being ignored while only tokens improve.

    Measured separately, because a joint reward can hide one head free-riding on the other.
    """
    _, _, policy = train_toy("per_token", updates=150, episodes=64, seed=0)
    env = ToyEnv(99)
    host_hits = tool_hits = tok_hits = n = 0
    with torch.no_grad():
        for _ in range(400):
            obs = env.reset()
            h = policy.enc(obs.unsqueeze(0))
            host = int(policy.host_head(h).argmax(-1))
            tool = int(policy.tool_head(
                torch.cat([h, policy.host_emb(torch.tensor([host]))], -1)).argmax(-1))
            host_hits += host == env.correct_host
            tool_hits += tool == env.correct_tool
            n += 1
    assert host_hits / n > 0.8, f"CRLA host head did not learn: {host_hits/n:.2f}"
    assert tool_hits / n > 0.8, f"CRLA tool head did not learn: {tool_hits/n:.2f}"


def test_gradient_magnitudes_are_comparable_across_heads():
    """Kill criterion: CRLA gradients must not vanish or explode vs token gradients."""
    from ppo.buffer import RolloutBuffer, compute_gae
    from ppo.ppo import PPO, PPOConfig
    torch.manual_seed(0)
    env, policy = ToyEnv(0), ToyPolicy()
    buf = RolloutBuffer()
    for _ in range(64):
        obs = env.reset()
        a = policy.act(obs)
        r = env.step(a["host"], a["tool"], a["tokens"])
        buf.add(obs=obs, host=a["host"], tool=a["tool"], tokens=a["tokens"],
                logp_tokens=a["logp_tokens"], logp_crla=a["logp_crla"],
                value=a["value"], reward=r, done=1.0)
    roll = compute_gae(buf.build(), gamma=0.99, lam=0.95)

    algo = PPO(policy, PPOConfig(epochs=1, minibatch_size=64, target_kl=None))
    algo.update(roll)
    gnorm = lambda mod: torch.cat(
        [p.grad.flatten() for p in mod.parameters() if p.grad is not None]).norm().item()
    g_crla = gnorm(policy.host_head) + gnorm(policy.tool_head)
    g_tok = gnorm(policy.ar_out) + gnorm(policy.ar)
    assert g_crla > 0 and g_tok > 0, "a head received no gradient at all"
    ratio = g_crla / g_tok
    assert 1e-3 < ratio < 1e3, f"gradient scale mismatch between heads: {ratio:.2e}"
