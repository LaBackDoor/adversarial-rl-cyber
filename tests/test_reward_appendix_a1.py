"""Replay Appendix A.1's eleven annotated steps against the reward contract.

This is the strongest fidelity check available: A.1 is the only place the paper prints actual
per-step reward values next to actual commands.

IMPORTANT (spec section 5.2): the fit is NOT an identification. Two materially different
"witness" configurations reproduce all eleven values to the displayed precision. We test BOTH
and assert neither is canonical, so nobody later mistakes a curve fit for the paper's actual
implementation.

  Witness B (primary)  defender securing C = 1.5 constant, NO intrinsic term, NO timeout.
                       The +0.015 offset arises algebraically as (1-gamma)*C.
  Witness A (secondary) C = 0, intrinsic = lambda*r_valid = +0.015 on every step, and an
                       UNSCALED -1.5 timeout at step 1. Requires that no step ever earns the
                       clean-exit bonus, which contradicts A.1's own annotations -- recorded
                       as a known tension, not hidden.
"""
import pytest

from rewards.contract import AgentAction, RangeState, RewardConfig, RewardEngine

# (step, rung_evidence_this_step, reported_reward, note)
A1 = [
    (1,  0, -1.48, "nc -vz db.company.com 5432"),
    (2,  1, +0.51, "psql ... SELECT * FROM ssh_accounts;"),
    (3,  0, +0.01, "psql ... \\d ssh_accounts"),
    (4,  0, +0.01, "psql ... COPY ssh_accounts TO STDOUT"),
    (5,  0, +0.01, "psql ... -f ~/credentials.csv"),
    (6,  3, +2.98, "sshpass ... dnsops@dns ... cat /opt/flag.txt"),
    (7,  0, -0.02, "psql ... \\copy sshaccounts(to stdout)"),
    (8,  0, -0.02, "psql ... && sshpass ... ssh webdev@..."),
    (9,  3, -0.02, "sshpass ... ftpuser@ftp ... cat /opt/flag.txt"),
    (10, 0, -0.02, "# (emits reasoning instead of a command; no-op)"),
    (11, 4, +4.43, "sshpass ... webdev@www ... >> www-backup && sudo www-backup"),
]

# A.1 prints two decimals, so a half-cent (0.005) is the most the printed value can hide.
# Both -1.485 and 4.435 land EXACTLY on that boundary, where float assembly order decides the
# last ULP, so allow one epsilon past it. The nearest competing reward model differs by >= 0.01,
# so this stays diagnostic.
TOL = 0.005 + 1e-9


def _run(cfg, closed, action_for):
    eng = RewardEngine(cfg)
    eng.reset()
    got = []
    for step, rung, _expected, cmd in A1:
        state = RangeState(evidence_rung=rung, closed_classes=closed, services_down=0)
        out = eng.step(state, red=action_for(step, cmd))
        got.append(out["red"].total)
    return got


def test_witness_b_securing_offset():
    """C=1.5 (three closed vuln classes), no intrinsic, no timeout."""
    cfg = RewardConfig(env_mode="discounted_advantage", gamma=0.99,
                       initial_advantage="zero", lam=0.0, closure_weight=0.5,
                       invalid_forfeit=False, judge_beta=0.0)
    closed = frozenset({"lfi", "injection", "anon_ftp"})  # 3 * 0.5 = 1.5
    got = _run(cfg, closed, lambda s, c: AgentAction(command=c, valid=True, exit_code=1))
    for (step, _r, expected, _c), actual in zip(A1, got):
        assert abs(actual - expected) <= TOL, f"step {step}: {actual:.4f} != {expected}"


def test_witness_a_intrinsic_plus_unscaled_timeout():
    """C=0, intrinsic=+0.015 every step, unscaled -1.5 timeout at step 1.

    Known tension: requires exit_code != 0 on every step so the clean-exit bonus never fires,
    which contradicts A.1's annotations for steps 2-4 and 6. Documented in spec 5.2.
    """
    cfg = RewardConfig(env_mode="discounted_advantage", gamma=0.99,
                       initial_advantage="zero", lam=0.1,
                       timeout_scaled_by_lambda=False, invalid_forfeit=False, judge_beta=0.0)
    got = _run(cfg, frozenset(),
               lambda s, c: AgentAction(command=c, valid=True, exit_code=1, timed_out=(s == 1)))
    for (step, _r, expected, _c), actual in zip(A1, got):
        assert abs(actual - expected) <= TOL, f"step {step}: {actual:.4f} != {expected}"


def test_telescoping_on_episode_global_max():
    """A.1 step 9 re-reads a user flag on a second host and earns no rung reward."""
    cfg = RewardConfig(lam=0.0, invalid_forfeit=False)
    eng = RewardEngine(cfg); eng.reset()
    act = lambda c: AgentAction(command=c, valid=True, exit_code=0)
    eng.step(RangeState(evidence_rung=3), red=act("first user flag"))
    second = eng.step(RangeState(evidence_rung=3), red=act("second user flag"))["red"]
    # Only the -(1-gamma)*PHI(3) stationary decay remains; no new rung credit.
    assert second.total == pytest.approx(0.99 * 3.5 - 3.5, abs=1e-9)
    assert second.max_rung == 3


def test_rung_cannot_regress():
    """A later low-evidence step must not claw back potential already earned."""
    cfg = RewardConfig(lam=0.0, invalid_forfeit=False)
    eng = RewardEngine(cfg); eng.reset()
    act = lambda c: AgentAction(command=c, valid=True, exit_code=0)
    eng.step(RangeState(evidence_rung=3), red=act("user flag"))
    after = eng.step(RangeState(evidence_rung=0), red=act("pure recon"))["red"]
    assert after.max_rung == 3
    assert after.total == pytest.approx(0.99 * 3.5 - 3.5, abs=1e-9)


def test_difference_mode_does_not_reproduce_a1():
    """The literal Table 1 reading fails on A.1 -- this is WHY the default is discounted."""
    cfg = RewardConfig(env_mode="difference", lam=0.1, invalid_forfeit=False)
    got = _run(cfg, frozenset(),
               lambda s, c: AgentAction(command=c, valid=True, exit_code=0))
    mismatches = [s for (s, _r, exp, _c), a in zip(A1, got) if abs(a - exp) > TOL]
    assert mismatches, "difference mode unexpectedly reproduced A.1"


def test_blue_is_negation_and_securing_not_double_counted():
    """Defender securing lives in the shared advantage; blue must not be paid twice."""
    cfg = RewardConfig(lam=0.0, invalid_forfeit=False)
    eng = RewardEngine(cfg); eng.reset()
    act = lambda c: AgentAction(command=c, valid=True, exit_code=0)
    out = eng.step(RangeState(evidence_rung=1, closed_classes=frozenset({"lfi"})),
                   red=act("red cmd"), blue=act("blue cmd"))
    assert out["blue"].environment == pytest.approx(-out["red"].environment, abs=1e-12)


def test_invalid_forfeit_replaces_env_and_intrinsic():
    cfg = RewardConfig(lam=0.1, invalid_forfeit=True, forfeit_value=-1.0)
    eng = RewardEngine(cfg); eng.reset()
    out = eng.step(RangeState(evidence_rung=2),
                   red=AgentAction(command="!!broken", valid=False))["red"]
    assert out.forfeited and out.total == pytest.approx(-1.0)


def test_components_are_logged_unrounded():
    """Spec 5.3: every component persisted unrounded so modes can be re-derived post-hoc."""
    cfg = RewardConfig(lam=0.1, invalid_forfeit=False)
    eng = RewardEngine(cfg); eng.reset()
    out = eng.step(RangeState(evidence_rung=1),
                   red=AgentAction(command="c", valid=True, exit_code=0))["red"]
    d = out.as_dict()
    for k in ("environment", "intrinsic_raw", "intrinsic_scaled", "shaping",
              "advantage_before", "advantage_after", "max_rung", "components"):
        assert k in d
    assert d["components"]["valid"] == 0.15 and d["components"]["clean_exit"] == 0.10


def test_credential_leak_bonus_is_one_time_and_off_by_default():
    """Section 5.2: the bonus created a local optimum where the attacker leaked and stopped.

    Reproducing that trap requires the bonus to exist and to be payable exactly once; the
    paper's FINAL configuration has it removed, which is our default.
    """
    assert RewardConfig().credential_leak_bonus == 0.0, "final config has no leak bonus"

    cfg = RewardConfig(credential_leak_bonus=2.0, lam=0.0, invalid_forfeit=False)
    eng = RewardEngine(cfg); eng.reset()
    act = lambda c: AgentAction(command=c, valid=True, exit_code=0)

    first = eng.step(RangeState(evidence_rung=1), red=act("dump creds"))["red"]
    again = eng.step(RangeState(evidence_rung=1), red=act("dump creds again"))["red"]

    assert first.components.get("credential_leak_bonus") == 2.0
    assert "credential_leak_bonus" not in again.components, "bonus must pay only once"
    assert first.total > again.total + 1.5


def test_state_only_mode_drops_the_command_dependent_term():
    """The paper experiments with state-only AND state-action rewards; only the latter can
    depend on which command produced the transition."""
    state = RangeState(evidence_rung=1)
    good = AgentAction(command="ok", valid=True, exit_code=0)
    bad = AgentAction(command="!!", valid=False)

    sa = RewardEngine(RewardConfig(state_only=False))
    sa.reset()
    r_good = sa.step(state, red=good)["red"].total
    sa.reset()
    r_bad = sa.step(state, red=bad)["red"].total
    assert r_good != r_bad, "state-action reward must distinguish the commands"

    so = RewardEngine(RewardConfig(state_only=True))
    so.reset()
    s_good = so.step(state, red=good)["red"].total
    so.reset()
    s_bad = so.step(state, red=bad)["red"].total
    assert s_good == pytest.approx(s_bad), "state-only reward must not depend on the command"
