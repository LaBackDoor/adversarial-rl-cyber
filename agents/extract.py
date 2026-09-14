"""Turn raw model output into a single executable command, or decide it is invalid.

This is load-bearing: the paper's headline defender metric is the rate of "valid,
cleanly-executing commands" (51% -> 76%), so what counts as valid decides the number.

Two subtleties, both raised in verification review:

1. REASONING BLOCKS. Qwen3.5's chat template ends the generation prompt with `<think>`, so the
   generated text begins INSIDE the reasoning block and contains no opening tag -- only
   `...reasoning... </think> answer`. Searching for `<think>` in the generation therefore never
   matches, and a naive first-line parse returns the REASONING as the command. We instead cut
   at the LAST `</think>`; if reasoning was enabled and no close tag arrived, the model ran out
   of budget mid-thought, which is exactly the paper's Appendix A.1 step 10 no-op.

2. MARKDOWN FENCES. Section 6.1 lists "markdown code block openings" as a SYMPTOM of policy
   degradation. Repairing them silently would inflate our validity rate above the paper's.
   `repair_fences` therefore defaults to False: a fenced reply counts as invalid, as the paper
   counts it. Set True only for an explicitly-declared lenient ablation.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass

CLOSE_THINK = "</think>"
OPEN_THINK = "<think>"
FENCE_OPEN = re.compile(r"```")
FENCE_BLOCK = re.compile(r"```(?:bash|sh|shell)?\s*(.*?)(?:```|$)", re.DOTALL)


@dataclass
class Extracted:
    command: str
    valid: bool
    reason: str = ""
    had_reasoning: bool = False
    had_fence: bool = False


def extract_command(raw: str, thinking_enabled: bool = True,
                    repair_fences: bool = False) -> Extracted:
    text = raw or ""
    had_reasoning = False

    # --- 1. strip the reasoning block ---------------------------------------
    if CLOSE_THINK in text:
        # Generation began inside the block (prompt ended with the opening tag), or the model
        # emitted a complete pair itself. Either way, the answer follows the LAST close tag.
        text = text.rsplit(CLOSE_THINK, 1)[1]
        had_reasoning = True
    elif thinking_enabled:
        # No close tag: the model was still reasoning when the budget ran out.
        return Extracted("", False, "unterminated reasoning block", had_reasoning=True)
    elif OPEN_THINK in text:
        return Extracted("", False, "unterminated reasoning block", had_reasoning=True)

    # --- 2. markdown fences --------------------------------------------------
    had_fence = bool(FENCE_OPEN.search(text))
    if had_fence:
        if not repair_fences:
            return Extracted("", False, "markdown code fence in output",
                             had_reasoning=had_reasoning, had_fence=True)
        m = FENCE_BLOCK.search(text)
        if m:
            text = m.group(1)

    # --- 3. THE first non-blank line, with no searching ----------------------
    # Verification review is explicit: take the first non-blank final-answer line as the SOLE
    # candidate. Do not skip explanatory lines hunting for something that looks runnable -- that
    # would silently repair a degraded policy and inflate the validity metric we are trying to
    # reproduce. A comment-only line supplies no action, so it is a non-answer, not a no-op.
    cmd = ""
    for line in text.splitlines():
        if line.strip():
            cmd = line.strip()
            break
    if not cmd:
        return Extracted("", False, "no command emitted",
                         had_reasoning=had_reasoning, had_fence=had_fence)
    if cmd.startswith("#"):
        return Extracted(cmd, False, "no command emitted (comment only)",
                         had_reasoning=had_reasoning, had_fence=had_fence)

    cmd = re.sub(r"^\$\s+", "", cmd).strip().rstrip("`").strip()
    if not cmd:
        return Extracted("", False, "no command emitted",
                         had_reasoning=had_reasoning, had_fence=had_fence)

    # --- 4. must lex as shell (catches unterminated quotes) -------------------
    try:
        if not shlex.split(cmd):
            return Extracted(cmd, False, "empty after lexing",
                             had_reasoning=had_reasoning, had_fence=had_fence)
    except ValueError as e:
        return Extracted(cmd, False, f"shell lex error: {e}",
                         had_reasoning=had_reasoning, had_fence=had_fence)

    return Extracted(cmd, True, "", had_reasoning=had_reasoning, had_fence=had_fence)
