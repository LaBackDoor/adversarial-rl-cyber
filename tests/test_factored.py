"""Unit tests for the factored PPO objective (spec section 9, Phase 1 acceptance)."""
import pytest
import torch

from ppo.buffer import RolloutBuffer, compute_gae
from ppo.factored import FactoredLogProbs, policy_surrogate, value_loss


def make(B=8, T=5, crla=-1.5, tok=-2.0, value=0.0):
    return FactoredLogProbs(
        logp_host=torch.full((B,), crla / 2), logp_tool=torch.full((B,), crla / 2),
        logp_tokens=torch.full((B, T), tok),
        entropy_crla=torch.zeros(B), entropy_tokens=torch.zeros(B),
        value=torch.full((B,), value))


@pytest.mark.parametrize("mode", ["joint", "per_token"])
def test_identical_policies_give_unit_ratio_and_zero_kl(mode):
    B, T = 8, 5
    f = make(B, T)
    loss, st = policy_surrogate(f, f.logp_crla, f.logp_tokens, torch.randn(B),
                                torch.ones(B, T, dtype=torch.bool), mode=mode)
    assert st["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    assert st["clipfrac"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("mode", ["joint", "per_token"])
def test_zero_advantage_gives_zero_policy_gradient(mode):
    """No reward signal must mean no policy update - guards against a leaking objective."""
    B, T = 8, 5
    host = torch.zeros(B, requires_grad=True)
    f = FactoredLogProbs(logp_host=host, logp_tool=torch.zeros(B),
                         logp_tokens=torch.zeros(B, T, requires_grad=True),
                         entropy_crla=torch.zeros(B), entropy_tokens=torch.zeros(B),
                         value=torch.zeros(B))
    loss, _ = policy_surrogate(f, torch.zeros(B), torch.zeros(B, T), torch.zeros(B),
                               torch.ones(B, T, dtype=torch.bool), mode=mode)
    loss.backward()
    assert torch.allclose(host.grad, torch.zeros(B), atol=1e-7)


@pytest.mark.parametrize("mode", ["joint", "per_token"])
def test_one_advantage_reaches_both_crla_and_token_params(mode):
    """The paper's factorization requires ONE scalar reward to credit BOTH heads."""
    B, T = 8, 5
    crla_p = torch.full((B,), -0.75, requires_grad=True)
    tok_p = torch.full((B, T), -2.0, requires_grad=True)
    f = FactoredLogProbs(logp_host=crla_p, logp_tool=torch.full((B,), -0.75),
                         logp_tokens=tok_p, entropy_crla=torch.zeros(B),
                         entropy_tokens=torch.zeros(B), value=torch.zeros(B))
    loss, _ = policy_surrogate(f, torch.full((B,), -1.5), torch.full((B, T), -2.0),
                               torch.ones(B), torch.ones(B, T, dtype=torch.bool), mode=mode)
    loss.backward()
    assert crla_p.grad is not None and crla_p.grad.abs().sum() > 0, "CRLA head got no gradient"
    assert tok_p.grad is not None and tok_p.grad.abs().sum() > 0, "token head got no gradient"


@pytest.mark.parametrize("mode", ["joint", "per_token"])
def test_positive_advantage_increases_logprob(mode):
    """Gradient descent on the surrogate must push a rewarded action UP."""
    B, T = 8, 5
    crla_p = torch.full((B,), -0.75, requires_grad=True)
    f = FactoredLogProbs(logp_host=crla_p, logp_tool=torch.full((B,), -0.75),
                         logp_tokens=torch.full((B, T), -2.0), entropy_crla=torch.zeros(B),
                         entropy_tokens=torch.zeros(B), value=torch.zeros(B))
    loss, _ = policy_surrogate(f, torch.full((B,), -1.5), torch.full((B, T), -2.0),
                               torch.ones(B), torch.ones(B, T, dtype=torch.bool), mode=mode)
    loss.backward()
    # d(loss)/d(logp) < 0 means a descent step raises logp.
    assert (crla_p.grad < 0).all()


def test_padding_is_excluded_from_the_objective():
    """Ragged command lengths must not let padding contribute gradient or ratio mass."""
    B, T = 4, 6
    mask = torch.zeros(B, T, dtype=torch.bool); mask[:, :3] = True
    old_tok = torch.full((B, T), -2.0)
    new_tok = old_tok.clone(); new_tok[:, 3:] = -99.0   # garbage in padded region
    f = FactoredLogProbs(logp_host=torch.full((B,), -0.75), logp_tool=torch.full((B,), -0.75),
                         logp_tokens=new_tok, entropy_crla=torch.zeros(B),
                         entropy_tokens=torch.zeros(B), value=torch.zeros(B))
    _, st = policy_surrogate(f, torch.full((B,), -1.5), old_tok, torch.ones(B), mask,
                             mode="per_token")
    assert st["approx_kl"] == pytest.approx(0.0, abs=1e-6)


def test_clipping_bounds_the_update():
    B, T = 16, 4
    f = make(B, T, crla=-0.1, tok=-0.1)          # policy moved a long way
    _, st = policy_surrogate(f, torch.full((B,), -5.0), torch.full((B, T), -5.0),
                             torch.ones(B), torch.ones(B, T, dtype=torch.bool),
                             clip_eps=0.2, mode="per_token")
    assert st["clipfrac"] > 0.5


def test_joint_ratio_variance_grows_with_length_per_token_does_not():
    """Why per_token is the default: the joint ratio is exp of a SUM over tokens.

    Measured, not asserted by opinion. A per-token drift of sigma=0.02 -- smaller than one
    PPO epoch induces -- already clips >10% of samples at realistic command lengths.
    """
    torch.manual_seed(0)
    clip_joint = {}
    for T in (3, 50):
        B = 256
        old = torch.randn(B, T) * 0.1 - 2.0
        new = old + torch.randn(B, T) * 0.02
        mask = torch.ones(B, T, dtype=torch.bool)
        f = FactoredLogProbs(logp_host=torch.full((B, ), -0.75),
                             logp_tool=torch.full((B,), -0.75), logp_tokens=new,
                             entropy_crla=torch.zeros(B), entropy_tokens=torch.zeros(B),
                             value=torch.zeros(B))
        adv = torch.randn(B)
        _, sj = policy_surrogate(f, torch.full((B,), -1.5), old, adv, mask, mode="joint")
        _, sp = policy_surrogate(f, torch.full((B,), -1.5), old, adv, mask, mode="per_token")
        clip_joint[T] = sj["clipfrac"]
        assert sp["clipfrac"] == pytest.approx(0.0, abs=1e-6), "per_token should not clip"
    assert clip_joint[50] > 0.10, f"expected joint blowup at T=50, got {clip_joint[50]}"
    assert clip_joint[3] < 0.01


def test_gae_matches_closed_form():
    buf = RolloutBuffer()
    for i in range(4):
        buf.add(obs=torch.zeros(3), host=0, tool=0, tokens=torch.arange(2),
                logp_tokens=torch.zeros(2), logp_crla=-0.5, value=0.0,
                reward=1.0 if i == 3 else 0.0, done=1.0 if i == 3 else 0.0)
    r = compute_gae(buf.build(), gamma=0.99, lam=0.95)
    gl = 0.99 * 0.95
    assert r.advantage[3].item() == pytest.approx(1.0)
    assert r.advantage[2].item() == pytest.approx(gl)
    assert r.advantage[1].item() == pytest.approx(gl ** 2)
    assert r.advantage[0].item() == pytest.approx(gl ** 3)


def test_value_clipping_limits_value_movement():
    old = torch.zeros(8)
    new = torch.full((8,), 10.0)
    ret = torch.full((8,), 10.0)
    unclipped = value_loss(new, old, ret, clip_eps=None)
    clipped = value_loss(new, old, ret, clip_eps=0.2)
    assert clipped > unclipped


def test_approx_kl_does_not_scale_with_command_length():
    """Early stopping must measure policy MOVEMENT, not how long the command was.

    Regression: approx_kl was the SUMMED joint log-ratio, so a 40-token command reported ~40x
    the drift of a short one and any fixed target_kl fired on every update.
    """
    torch.manual_seed(0)
    kls = {}
    for T in (5, 40):
        B = 32
        old_tok = torch.full((B, T), -2.0)
        new_tok = old_tok + 0.05                      # same per-token drift at both lengths
        mask = torch.ones(B, T, dtype=torch.bool)
        f = FactoredLogProbs(logp_host=torch.full((B,), -0.75),
                             logp_tool=torch.full((B,), -0.75), logp_tokens=new_tok,
                             entropy_crla=torch.zeros(B), entropy_tokens=torch.zeros(B),
                             value=torch.zeros(B))
        _, st = policy_surrogate(f, torch.full((B,), -1.5), old_tok, torch.ones(B), mask,
                                 mode="per_token")
        kls[T] = st["approx_kl"]
    assert kls[40] == pytest.approx(kls[5], rel=0.15), (
        f"KL scaled with length: T=5 -> {kls[5]:.5f}, T=40 -> {kls[40]:.5f}")


def test_accumulated_microbatches_equal_one_large_batch():
    """Gradient accumulation must reproduce the full-batch objective for RAGGED commands.

    Regression: a single len(sub)/len(idx) scale is right for the per-SAMPLE CRLA term and
    wrong for the per-TOKEN term. With commands of length 10 and 100 it gave short-command
    tokens 1/20 of the gradient and long-command tokens 1/200 instead of 1/110 each --
    changing gradient DIRECTION, not just scale.
    """
    torch.manual_seed(0)
    B, T = 2, 100
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[0, :10] = True          # short command
    mask[1, :100] = True         # long command
    old_crla = torch.full((B,), -1.5)
    old_tok = torch.full((B, T), -2.0)
    adv = torch.tensor([1.0, -1.0])

    def make(requires_grad=True):
        c = torch.full((B,), -0.75, requires_grad=requires_grad)
        t = torch.full((B, T), -2.0, requires_grad=requires_grad)
        return c, t, FactoredLogProbs(
            logp_host=c, logp_tool=torch.full((B,), -0.75), logp_tokens=t,
            entropy_crla=torch.zeros(B), entropy_tokens=torch.zeros(B), value=torch.zeros(B))

    n_tok = int(mask.sum())
    # one big batch
    c1, t1, f1 = make()
    loss, _ = policy_surrogate(f1, old_crla, old_tok, adv, mask,
                               n_samples_total=B, n_tokens_total=n_tok)
    loss.backward()
    full_c, full_t = c1.grad.clone(), t1.grad.clone()

    # the same thing as two microbatches of one, with the SAME totals
    c2, t2, _ = make()
    acc_c = torch.zeros(B); acc_t = torch.zeros(B, T)
    for i in range(B):
        ci = torch.full((1,), -0.75, requires_grad=True)
        ti = torch.full((1, T), -2.0, requires_grad=True)
        fi = FactoredLogProbs(logp_host=ci, logp_tool=torch.full((1,), -0.75), logp_tokens=ti,
                              entropy_crla=torch.zeros(1), entropy_tokens=torch.zeros(1),
                              value=torch.zeros(1))
        li, _ = policy_surrogate(fi, old_crla[i:i+1], old_tok[i:i+1], adv[i:i+1],
                                 mask[i:i+1], n_samples_total=B, n_tokens_total=n_tok)
        li.backward()
        acc_c[i] = ci.grad[0]; acc_t[i] = ti.grad[0]

    assert torch.allclose(full_c, acc_c, atol=1e-6), "CRLA gradient differs under accumulation"
    assert torch.allclose(full_t, acc_t, atol=1e-6), "token gradient differs under accumulation"


def test_joint_mode_does_not_overflow_to_nan():
    """exp() of a SUMMED log-ratio overflows float32; the loss looks finite, backward is NaN."""
    B, T = 4, 100
    old_tok = torch.full((B, T), -2.0)
    new_tok = torch.full((B, T), -1.0, requires_grad=True)   # +1 per token over 100 tokens
    mask = torch.ones(B, T, dtype=torch.bool)
    f = FactoredLogProbs(logp_host=torch.full((B,), -0.75), logp_tool=torch.full((B,), -0.75),
                         logp_tokens=new_tok, entropy_crla=torch.zeros(B),
                         entropy_tokens=torch.zeros(B), value=torch.zeros(B))
    loss, st = policy_surrogate(f, torch.full((B,), -1.5), old_tok, torch.ones(B), mask,
                                mode="joint")
    loss.backward()
    assert torch.isfinite(loss), "loss must be finite"
    assert torch.isfinite(new_tok.grad).all(), "backward produced non-finite gradients"


def test_singleton_advantage_normalisation_is_not_nan():
    """A one-transition rollout must not poison the update with NaN advantages."""
    from ppo.buffer import normalize
    assert torch.isfinite(normalize(torch.tensor([2.5]))).all()
    assert torch.isfinite(normalize(torch.tensor([1.0, 3.0]))).all()


def test_recompute_chunks_match_training_chunks():
    """Recompute must use identical batch COMPOSITION, or it reintroduces the bias it removes."""
    from ppo.ppo import PPO, PPOConfig
    from tests.toy import ToyPolicy
    algo = PPO(ToyPolicy(), PPOConfig(minibatch_size=5, grad_accum_microbatch=3,
                                      target_kl=None))
    batches = algo._partition(10, shuffle=False)
    micro = algo._microbatches(batches, 10)
    assert [t.tolist() for t in micro] == [[0, 1, 2], [3, 4], [5, 6, 7], [8, 9]]
