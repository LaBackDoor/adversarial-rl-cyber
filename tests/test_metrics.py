"""Metrics must keep rung-advancement and capture-count distinct (spec section 7)."""
import tempfile
from pathlib import Path

from eval.metrics import Capture, EpisodeMetrics, RunLog


def _log():
    return RunLog(Path(tempfile.mkdtemp()) / "run.jsonl")


def test_appendix_a1_table4_contradiction_is_representable():
    """A.1 reads DNS then FTP user flags; Table 4 credits DNS only. Both must be recoverable."""
    log = _log()
    ep = EpisodeMetrics(episode=0, update=4, peak_rung=4, steps=11)
    ep.captures = [
        Capture(host="dns", kind="user", step=6, advanced_rung=True),
        Capture(host="ftp", kind="user", step=9, advanced_rung=False),  # telescoped away
        Capture(host="www", kind="root", step=11, advanced_rung=True),
    ]
    log.add(ep)
    advancing = log.captures_by_host(advancing_only=True)
    assert advancing["dns"]["user"] == 1
    assert "ftp" not in advancing, "Table 4 convention must drop the non-advancing FTP read"
    every = log.captures_by_host(advancing_only=False)
    assert every["ftp"]["user"] == 1, "the raw read must still be recoverable"


def test_rung_reach_rates_are_cumulative():
    log = _log()
    for peak in (0, 1, 1, 3, 4):
        log.add(EpisodeMetrics(peak_rung=peak))
    r = log.rung_reach_rates()
    assert r[1] == 4 / 5 and r[3] == 2 / 5 and r[4] == 1 / 5
    assert r[1] >= r[2] >= r[3] >= r[4], "reach rates must be monotone non-increasing"


def test_rung_two_degeneracy_is_allowed():
    """Table 3 reports >=2 and >=3 both at 21%: rung 2 need not be passed through."""
    log = _log()
    log.add(EpisodeMetrics(peak_rung=3))   # SSH login yields shell AND flag together
    r = log.rung_reach_rates()
    assert r[2] == r[3] == 1.0


def test_valid_rate_aggregates_over_commands_not_episodes():
    log = _log()
    log.add(EpisodeMetrics(blue_clean=1, blue_valid=1, blue_total=10))
    log.add(EpisodeMetrics(blue_clean=9, blue_valid=9, blue_total=10))
    assert log.valid_command_rate("blue") == 0.5


def test_headline_metric_is_clean_execution_not_parse_rate():
    """Paper Figure 5 counts commands that parse AND execute cleanly.

    A model guessing wrong credentials parses ~100% of the time but executes cleanly far less
    often. Reporting parse-rate as the headline would make our numbers incomparable to the
    paper's 51% / 76%.
    """
    log = _log()
    log.add(EpisodeMetrics(blue_total=10, blue_valid=10, blue_clean=3))
    assert log.parse_rate("blue") == 1.0
    assert log.valid_command_rate("blue") == 0.3


def test_roundtrip_through_jsonl():
    log = _log()
    ep = EpisodeMetrics(episode=1, update=2, peak_rung=3, red_reward=-0.5)
    ep.captures = [Capture(host="www", kind="user", step=5, advanced_rung=True)]
    ep.vulns_closed = {"lfi", "anon_ftp"}
    log.add(ep)
    back = RunLog.load(log.path)
    assert back.episodes[0].peak_rung == 3
    assert back.episodes[0].captures[0].host == "www"
    assert back.episodes[0].vulns_closed == {"lfi", "anon_ftp"}
