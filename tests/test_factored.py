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
