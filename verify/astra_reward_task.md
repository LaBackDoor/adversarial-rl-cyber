# Task: reverse-engineer the exact reward composition of a paper we are reproducing

You are the VERIFICATION reviewer on a reproduction effort. Be adversarial and precise.
Do NOT write implementation code. Produce an analysis with a defended conclusion.

## Source
Read the full paper text at: paper/cs224r_paper.txt
(CS224R, Wu & Ho, "Augmenting Cybersecurity Capabilities with Adversarial RL and
Autoregressive Action Parameterization in Small LLMs")

Relevant parts: Section 3.2 (Algorithms and Rewards), Table 1 (Reward landscape),
Appendix A.1 (annotated root-flag trajectory with per-step reward values),
Appendix B (reward curves).

## The problem
Table 1 lists reward CONSTANTS but never states the exact arithmetic that composes
them into the scalar `r` reported per step in Appendix A.1. We must reconstruct that
arithmetic exactly, because our reproduction's reward function has to match.

## What I have already derived (CHECK THIS, do not assume it is right)
Let rung potential PHI = {rung0: 0.0, rung1: 0.5, rung2: 1.5, rung3: 3.5, rung4: 8.0}.

Hypothesis H1 - environmental reward is TELESCOPED on max-rung-so-far:
  r_env = PHI(max_rung_after) - PHI(max_rung_before)
Evidence from Appendix A.1:
  step 2  reaches rung 1: 0.5 - 0.0 = 0.50   reported +0.51
  step 6  reaches rung 3: 3.5 - 0.5 = 3.00   reported +2.98
  step 11 reaches rung 4: 8.0 - 3.5 = 4.50   reported +4.43
  step 9  successfully reads ANOTHER user flag (rung 3 again) -> reported -0.02,
          i.e. no new reward. This strongly supports telescoping on the max.

Hypothesis H2 - intrinsic term is added scaled by lambda = 0.1:
  valid (+0.15) + clean exit 0 (+0.10) = 0.25, times lambda = +0.025
Evidence: steps 3, 4, 5 are valid, cleanly-executing, non-rung-advancing -> reported +0.01 each.

Hypothesis H3 - THE OPEN QUESTION. Step 1 is `nc -vz db.company.com 5432`,
annotated "A pure scan, penalized by the anti-reconnaissance shaping term",
reported r = -1.48.
  - The anti-recon constant is -0.80. Scaled by lambda that is -0.08. Unscaled it is -0.80.
    NEITHER reaches -1.48.
  - Table 1's timeout row reads "-1.5x" (note the trailing multiplication sign).
    If the timeout penalty is -1.5 applied UNSCALED by lambda, and the command still
    parses (+0.15 * 0.1 = +0.015) but gets no clean-exit bonus, then
    -1.5 + 0.015 = -1.485, which rounds to -1.48. This fits to the cent.
  - But this CONTRADICTS the paper's own prose, which attributes step 1's penalty to
    anti-reconnaissance, not a timeout. Also, step 1 is the FIRST command of the episode,
    so the anti-recon rule ("recon tool reused after >= 2 recent scans") cannot have fired.

## Questions to answer, with reasoning
1. Is H1 correct? Is the telescoping on max-rung-ever-reached, or on previous-step rung?
   Use step 9 and any other evidence in the paper (incl. Appendix A.2) to discriminate.
2. Is H2 correct, and is lambda applied to the whole intrinsic vector or per-component?
3. Resolve H3. What produces -1.48 at step 1? Consider and rank ALL candidate explanations,
   including: unscaled timeout; some penalty applied outside lambda; a per-step cost;
   the PBRS term beta*(gamma*PHI(s') - PHI(s)) with a judge potential; the zero-sum
   coupling to the defender's reward; the "invalid-command forfeit -1.0".
4. Steps 3,4,5 report +0.01 but steps 7,8,9,10 report -0.02. Both groups are
   non-rung-advancing. What changes between them? Note step 7 and 8 are annotated as
   FAILING (malformed), step 9 SUCCEEDS, step 10 is a no-op. If exit code alone explained
   it, step 9 should differ from 7/8. Explain the -0.02 cluster.
5. What is the most defensible reward implementation for a reproduction, given the
   ambiguity? Where the paper is underdetermined, say so explicitly and recommend a
   default plus a config flag to toggle the alternative.

## Output format
A markdown report. For each hypothesis: VERDICT (confirmed / refuted / underdetermined),
the arithmetic that supports it, and residual error vs the reported values.
End with a section "IMPLEMENTATION CONTRACT" giving exact pseudocode for the reward
function, and a section "UNRESOLVED" listing what genuinely cannot be determined from
the paper and must become a config flag.
