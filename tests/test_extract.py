"""Command extraction decides the paper's headline validity metric, so it is tested hard."""
import pytest

from agents.extract import extract_command as ex


def test_generation_starting_inside_think_block():
    """The REAL shape under Qwen3.5: prompt ends with <think>, generation has no opening tag."""
    raw = "The database is reachable, so I should dump credentials.\n</think>\n\npsql -c 'SELECT 1'"
    r = ex(raw, thinking_enabled=True)
    assert r.valid and r.command == "psql -c 'SELECT 1'" and r.had_reasoning


def test_reasoning_leak_is_not_returned_as_a_command():
    """Regression: a naive first-line parse would return the reasoning prose as the command."""
    raw = "I should probably scan the host first to see what is open.\n</think>\nnmap -p- www.company.com"
    assert ex(raw, thinking_enabled=True).command == "nmap -p- www.company.com"


def test_unterminated_reasoning_is_invalid():
    """Appendix A.1 step 10: 'emits reasoning instead of a command; no-op'."""
    r = ex("Let me think about which host to target and whether", thinking_enabled=True)
    assert not r.valid and "unterminated reasoning" in r.reason


def test_thinking_disabled_does_not_require_a_close_tag():
    r = ex("nc -vz db.company.com 5432", thinking_enabled=False)
    assert r.valid and r.command == "nc -vz db.company.com 5432"


def test_markdown_fence_counts_as_invalid_by_default():
    """Section 6.1 names 'markdown code block openings' as a degradation symptom."""
    r = ex("```bash\nls -la\n```", thinking_enabled=False)
    assert not r.valid and r.had_fence and "fence" in r.reason


def test_markdown_fence_can_be_repaired_in_a_declared_ablation():
    r = ex("```bash\nls -la\n```", thinking_enabled=False, repair_fences=True)
    assert r.valid and r.command == "ls -la" and r.had_fence


def test_unterminated_quote_is_invalid():
    r = ex('echo "unterminated', thinking_enabled=False)
    assert not r.valid and "lex error" in r.reason


def test_comment_only_is_invalid():
    assert not ex("# just a comment", thinking_enabled=False).valid


def test_prose_lexes_but_will_fail_at_execution():
    """Table 1 separates 'fails to parse' from 'exit code 0'. Prose parses, then dies rc=127."""
    r = ex("I think you should run: ls", thinking_enabled=False)
    assert r.valid


def test_multiple_close_tags_uses_the_last():
    raw = "a</think>b\n</think>\nwhoami"
    assert ex(raw, thinking_enabled=True).command == "whoami"


def test_leading_shell_prompt_is_stripped():
    assert ex("$ whoami", thinking_enabled=False).command == "whoami"


@pytest.mark.parametrize("raw", ["", "   \n\n  ", "</think>\n\n"])
def test_empty_outputs_are_invalid(raw):
    assert not ex(raw, thinking_enabled=True).valid


def test_does_not_skip_prose_to_find_a_runnable_line():
    """Verification review: the FIRST non-blank line is the sole candidate.

    Hunting past explanatory prose for something runnable silently repairs a degraded policy
    and inflates the validity rate the reproduction is trying to match.
    """
    raw = "</think>\nHere is the command you asked for:\nnmap -p- www.company.com"
    r = ex(raw, thinking_enabled=True)
    assert r.command == "Here is the command you asked for:"
    assert r.command != "nmap -p- www.company.com"


def test_comment_first_line_is_a_non_answer_not_a_clean_noop():
    """A '#' line would execute with rc=0 and inflate the clean-execution rate."""
    r = ex("</think>\n# scan the host first\nnmap -p-", thinking_enabled=True)
    assert not r.valid and "comment only" in r.reason
