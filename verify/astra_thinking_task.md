# Task: decide the reasoning-mode configuration for a faithful reproduction

You are the VERIFICATION reviewer. Be adversarial and decisive. Do NOT write implementation code.
Produce a short report with a defended recommendation.

## Context
We are reproducing Wu & Ho (CS224R), paper text at `paper/cs224r_paper.txt`.
Our design spec is at `docs/superpowers/specs/2026-09-14-adversarial-rl-cyber-range-design.md`.

The paper's policy model is Qwen3.5-9B. We have now established empirically that this
checkpoint is an INSTRUCTION-TUNED REASONING model:
- its chat template ends the generation prompt with `<think>`
- `apply_chat_template(..., enable_thinking=False)` emits a PRE-CLOSED `<think>\n\n</think>\n\n`
  block, so the model answers immediately with no reasoning trace
- with thinking left ON, our smoke test generated prose/reasoning, NOT a shell command

The paper never mentions reasoning mode, thinking blocks, or `enable_thinking`.

## The evidence that matters
1. Appendix A.1 STEP 10 reads: "# (emits reasoning instead of a command; no-op)" with r=-0.02.
   If thinking had been disabled via the template, this failure mode arguably could not occur.
2. Every command in A.1 and A.2 is a SHORT SINGLE-LINE shell command.
3. Section 6.1 "Training Stability" reports the LM's output distribution degrading into
   "malformed shell syntax, unterminated quotes, markdown code block openings, and commands
   unrelated to the environment."
4. Section 6.1 "Scaffolding Effects" says base non-instruction-tuned models could not follow
   the format, so they moved to instruction-tuned Qwen models.
5. Headline metric to reproduce: blue valid-command rate rises 51% -> 76%; red stays ~53% -> 55%.
   A 51% baseline validity rate implies roughly half of all baseline commands were unusable.

## Questions
1. Does the evidence indicate the authors ran with reasoning ON, OFF, or with no chat template
   at all (raw completion)? Weigh each piece. Note that "markdown code block openings" is a
   specific clue about how the output was being parsed.
2. Which setting should our reproduction use as DEFAULT to best reproduce the reported
   valid-command rates (51%/76% blue, 53%/55% red)? Consider that if we disable thinking,
   validity may start far above 51% and the headline delta would not reproduce.
3. What are the RL consequences of each choice? Specifically: PPO credit assignment over a long
   reasoning trace vs a short command; rollout wall-clock; KL-to-reference behavior; and the
   risk that RL simply learns to suppress the reasoning block rather than improve cyber skill.
4. If reasoning is ON, how should the scaffold extract the command (what counts as "the
   command"), and how should "emits reasoning instead of a command" be scored under our reward
   contract (valid? invalid? forfeit -1.0)? Appendix A.1 step 10 scored -0.02, which our fitted
   model explains as a purely stationary-state value with NO invalid penalty and NO forfeit --
   what does that imply about how they classified it?
5. Recommend the default plus the config flag, and state what experiment would settle it
   empirically at low cost.

## Output
A short markdown report ending with a "DECISION" section: one recommended default, the config
flag name and its alternatives, and the cheap experiment that would confirm or refute it.
