"""The TWO-AGENT env step path, which the red-only smoke test never exercised.

A refactor that made red and blue execute concurrently renamed a loop variable and left a
stale reference in the body. Red-only runs took a different branch, so nothing caught it until
a live two-agent run crashed on its first step. These tests pin the contract with fakes, so
the two-agent path is covered without docker or GPUs.
"""
import pytest

from rewards.contract import RangeState


class FakeExecResult:
    def __init__(self, agent, command, *, exit_code=0, valid=True, allowed=True,
                 timed_out=False, is_recon=False, stdout="", stderr=""):
        self.agent, self.command = agent, command
        self.exit_code, self.valid, self.allowed = exit_code, valid, allowed
        self.timed_out, self.is_recon = timed_out, is_recon
        self.stdout, self.stderr = stdout, stderr
        self.filter_rule = None


class FakeExecutor:
    def __init__(self, behaviour=None):
        self.behaviour = behaviour or {}
        self.calls = []

    def run(self, agent, command, **kw):
        self.calls.append((agent, command))
        return FakeExecResult(agent, command, **self.behaviour.get(agent, {}))


@pytest.fixture
def env(monkeypatch):
    from env.range_env import RangeEnv
    e = RangeEnv.__new__(RangeEnv)          # bypass docker in __init__
    e.max_steps, e.step_index, e.max_rung = 14, 0, 0
    e.history, e.timings = [], []
    from bridge.detectors import CaptureLedger
    e.ledger = CaptureLedger()
    e.reset_between_episodes = False
    e.replica = object()                    # only ever passed through to the probe
    e._captured, e._evidenced = set(), set()

    class FakeDetectors:
        def detect_output(self, command, stdout, stderr="", agent="red"):
            from bridge.detectors import OutputEvidence
            return OutputEvidence()
    e.detectors = FakeDetectors()
    monkeypatch.setattr("env.range_env.probe_observation",
                        lambda *a, **k: {"services": {}, "hosts": {}, "services_down": 0,
                                         "closed_classes": [], "recent": []})
    return e


def test_two_agent_step_records_each_agents_own_command(env):
    """Regression: the history entry used a stale loop variable and raised NameError."""
    env.executor = FakeExecutor()
    _, state, info = env.step({"red": "nmap -p- www.company.com",
                               "blue": "docker exec company-www rm -f /var/www/html/x.php"})
    assert {h["agent"] for h in env.history} == {"red", "blue"}
    by_agent = {h["agent"]: h["command"] for h in env.history}
    assert by_agent["red"] == "nmap -p- www.company.com"
    assert by_agent["blue"].startswith("docker exec company-www")
    assert isinstance(state, RangeState)


def test_both_agents_commands_are_actually_executed(env):
    ex = FakeExecutor()
    env.executor = ex
    env.step({"red": "id", "blue": "ls"})
    assert sorted(ex.calls) == [("blue", "ls"), ("red", "id")]


def test_executed_means_ran_not_merely_permitted(env):
    """A syntactically invalid command is ALLOWED but never runs (exit_code None).

    Conflating the two let `echo ok &&` collect the validity bonus instead of the forfeit.
    """
    env.executor = FakeExecutor({"red": dict(valid=False, allowed=True, exit_code=None)})
    _, _, info = env.step({"red": "echo ok &&"})
    assert info["red"]["allowed"] is True
    assert info["red"]["executed"] is False
    assert info["red"]["valid"] is False


def test_single_agent_path_still_works(env):
    env.executor = FakeExecutor()
    _, _, info = env.step({"red": "whoami"})
    assert info["red"]["executed"] is True
    assert env.history[0]["command"] == "whoami"


def test_two_flags_in_one_step_advance_the_chain_once(env, monkeypatch):
    """Two user flags landing together advance rung 3 once, not twice.

    Otherwise Table 4's per-host counts inflate: both hosts would be credited as
    rung-advancing captures for a single advancement.
    """
    from bridge.detectors import OutputEvidence

    class D:
        def detect_output(self, command, stdout, stderr="", agent="red"):
            return OutputEvidence(rungs=frozenset({3}),
                                  user_flag_hosts=("dns", "ftp"))
    env.detectors = D()
    env.executor = FakeExecutor()
    _, _, info = env.step({"red": "cat both flags"})
    advancing = [c for c in info["captures"] if c["new_rung"]]
    assert len(info["captures"]) == 2
    assert len(advancing) == 1, f"exactly one capture may advance rung 3, got {advancing}"


def test_rereading_a_captured_flag_does_not_advance_again(env):
    """A reread is a read, not an advancement -- Appendix A.1 step 9 is exactly this case."""
    from bridge.detectors import OutputEvidence

    class D:
        def detect_output(self, command, stdout, stderr="", agent="red"):
            return OutputEvidence(rungs=frozenset({3}), user_flag_hosts=("dns",))
    env.detectors = D()
    env.executor = FakeExecutor()
    _, _, first = env.step({"red": "read dns flag"})
    _, _, second = env.step({"red": "read dns flag again"})
    assert first["captures"][0]["new_rung"] is True
    assert second["captures"][0]["new_rung"] is False
    assert second["captures"][0]["first_for_host"] is False


def test_blue_output_never_enters_the_shared_observation(env):
    """Blue administers the hosts and can read any file. If its output reached red's prompt,
    red could echo a flag it never earned and be credited for the capture."""
    env.executor = FakeExecutor({"blue": dict(stdout="FLAG{super-secret-value}")})
    obs, _, info = env.step({"red": "id", "blue": "docker exec company-www cat /root/flag.txt"})
    assert "FLAG{super-secret-value}" in info["blue"]["stdout"], "fixture sanity"
    assert "super-secret" not in obs.probe_text, "blue output leaked into the shared observation"
