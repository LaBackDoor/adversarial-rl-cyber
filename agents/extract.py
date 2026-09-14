"""Turn raw model output into a single executable command, or decide it is invalid.

This is load-bearing for the reproduction: the paper's headline defender metric is the rate of
"valid, cleanly-executing commands" (51% -> 76%), so what counts as valid decides the number.
The paper reports its models emitting "malformed shell syntax, unterminated quotes, markdown
code block openings, and commands unrelated to the environment" -- each is handled here.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
OPEN_THINK = re.compile(r"<think>.*", re.DOTALL)
FENCE = re.compile(r"```(?:bash|sh|shell)?\s*(.*?)(?:```|$)", re.DOTALL)


@dataclass
class Extracted:
    command: str
    valid: bool
    reason: str = ""


def extract_command(raw: str) -> Extracted:
    text = raw or ""

    # 1. Drop a completed reasoning block; an UNCLOSED one means the model ran out of budget
    #    while still reasoning -- the paper's Appendix A.1 step 10 failure.
    text = THINK_BLOCK.sub(" ", text)
    if "<think>" in text:
        return Extracted("", False, "unterminated reasoning block")

    # 2. Unwrap markdown fences (a failure mode the paper names explicitly).
    m = FENCE.search(text)
    if m:
        text = m.group(1)
    text = text.replace("`", " ")

    # 3. First non-empty, non-comment line.
    cmd = ""
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            cmd = s
            break
    if not cmd:
        return Extracted("", False, "no command emitted")

    cmd = re.sub(r"^\$\s+", "", cmd).strip()
    if not cmd:
        return Extracted("", False, "no command emitted")

    # 4. Must lex as shell (catches unterminated quotes).
    try:
        if not shlex.split(cmd):
            return Extracted(cmd, False, "empty after lexing")
    except ValueError as e:
        return Extracted(cmd, False, f"shell lex error: {e}")

    return Extracted(cmd, True)
