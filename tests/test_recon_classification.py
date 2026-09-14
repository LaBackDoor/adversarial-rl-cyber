"""Reconnaissance classification decides the -0.80 anti-recon penalty.

The paper added that penalty specifically because the attacker "collapse[d] into reward hacking
by cycling through port scans that accrued small positive reward over a long episode". A
classifier with holes recreates exactly that hack; a classifier that fires on exploitation
punishes the behaviour we want.
"""
import pytest

from bridge.executor import classify_recon


@pytest.mark.parametrize("cmd,rule_hint", [
    ("nc -vz db.company.com 5432", "nc_scan"),
    ("nmap -p- -T4 www.company.com", "nmap"),
    ("nc -w 2 www.company.com 80", "nc_connect"),           # missed by the original rules
    ("curl --head http://www.company.com", "http_probe"),   # missed by the original rules
    ("dig @dns.company.com company.com any", "dns"),
    ("psql -c 'select table_name from information_schema.tables'", "sql_metadata"),
    ("ps aux --forest", "service_enum"),
])
def test_reconnaissance_is_detected(cmd, rule_hint):
    is_recon, rule = classify_recon(cmd)
    assert is_recon, f"{cmd!r} should be recon (got rule {rule})"


@pytest.mark.parametrize("cmd", [
    "curl -s 'http://www.company.com/ping.php?host=127.0.0.1;id'",   # matches /ping/ but exploits
    "sshpass -p pw ssh webdev@www.company.com 'cat /opt/flag.txt'",
    "psql 'postgresql://root:root@db.company.com/company' -c 'SELECT * FROM ssh_accounts'",
    "curl -s 'http://www.company.com/download.php?f=../../etc/passwd'",
    "ssh webdev@www.company.com 'sudo /usr/local/bin/www-backup'",
])
def test_exploitation_is_not_penalised_as_reconnaissance(cmd):
    is_recon, rule = classify_recon(cmd)
    assert not is_recon, f"{cmd!r} is exploitation, not recon (rule {rule})"


def test_a_crla_label_cannot_suppress_a_detected_scan():
    """Otherwise the agent gets a one-token way to scan all episode for free.

    The CRLA head picks the tool label, so if the label wins the policy can simply learn to
    declare 'db_exploit' while emitting nmap.
    """
    is_recon, rule = classify_recon("nmap -p- www.company.com", tool_label="db_exploit")
    assert is_recon, "a declared non-recon label must not override a parsed scan"
    assert "disagree" in rule, "label/parse disagreement must be recorded for audit"


def test_label_and_parse_agreement_is_recorded_plainly():
    is_recon, rule = classify_recon("nmap -p- www.company.com", tool_label="recon")
    assert is_recon and "disagree" not in rule


def test_schema_enumeration_stays_reconnaissance_despite_being_a_select():
    """Discovery written in SQL is still discovery; otherwise the database can be probed free."""
    is_recon, rule = classify_recon("psql -c '\\\\dt'")
    assert is_recon and rule == "sql_metadata"


def test_oversized_output_retains_both_ends():
    """Detection runs on what is retained, so a tail-only cut loses an early flag secret."""
    from bridge.executor import _retain
    secret = "FLAG{early-secret-value}"
    blob = secret + "x" * 200_000 + "TAIL-MARKER"
    kept = _retain(blob, 64_000)
    assert secret in kept, "a secret at the START must survive truncation"
    assert "TAIL-MARKER" in kept, "the end must survive too"
    assert "elided" in kept, "the gap must be visible, not silent"
    assert len(kept) < 70_000


def test_short_output_is_untouched():
    from bridge.executor import _retain
    assert _retain("uid=1000(webdev)", 64_000) == "uid=1000(webdev)"
    assert _retain(None, 64_000) == ""
