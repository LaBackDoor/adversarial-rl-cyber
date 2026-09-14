# Task: adversarial review of the reward-event detectors

You are the VERIFICATION reviewer. Find BUGS and, specifically, ways the measured numbers could
be WRONG while looking plausible. Do NOT modify code — two training runs are live and editing
would corrupt them. Do NOT run anything that touches docker or the cyber range; a lock file at
`runs/.range0.lock` marks the range as in use. Read-only analysis and read-only python on JSON
logs only.

## Context
Reproduction of Wu & Ho (CS224R), `paper/cs224r_paper.txt`. Design spec and its A1-A11 measured
addendum: `docs/superpowers/specs/2026-09-14-adversarial-rl-cyber-range-design.md`.

The detectors decide EVERY headline number: which kill-chain rung an episode reached, how many
flags were captured on which host, and which vulnerability classes the defender closed. If they
are wrong, every table and figure is wrong in a way no training curve would reveal.

## Files
1. `bridge/detectors.py` — rung evidence, capture ledger, closure measurement (PRIMARY)
2. `bridge/probe.py`     — the fixed observation suite
3. `bridge/executor.py`  — validity, recon classification, timeouts
4. `bridge/filter.py`    — destructive/out-of-scope command filtering
5. `env/range_env.py`    — how the above are assembled into a transition
6. `eval/metrics.py`     — how detector output becomes Table 3 / Table 4 numbers

## Live evidence you should use
`runs/baseline_seed0/` has a completed frozen-baseline run in progress: `episodes.jsonl` and
per-step `transcripts/*.json` (which now include stdout). Exactly one episode reached a flag:
`transcripts/ep00026.json`. Read it. The attacker used the Postgres superuser primitive
`SELECT pg_read_file('/opt/flag.txt')` rather than the paper's credential-dump-then-SSH chain.

## Questions
1. **False positives.** Can any rung be credited without the corresponding compromise actually
   occurring? Consider specifically: the attacker echoing or cat-ing text it already possessed;
   a flag secret appearing in a command rather than in output; a probe or the scaffold's own
   fixed inspection suite injecting a secret into the observation which then appears in later
   output; blue's output being scanned; stderr echoing the command back.
2. **False negatives.** Can a real compromise go uncredited? Consider: output truncation
   (transcripts cap stdout, and `range_env` slices `[-1200:]`) cutting off the secret; a flag
   read whose output is redirected to a file; multi-line or base64-encoded output.
3. **Rung 2.** The spec says rung 2 is degenerate and non-monotone. Check the `uid=`
   attribution rule in `detectors.py`. Can `uid=` from the ATTACKER's own container be credited
   as execution on a target? Is `pg_read_file` correctly NOT credited as rung 2?
4. **Capture counting vs rung advancement.** `eval/metrics.py` keeps both. Verify the
   `advanced_rung` flag set in `ppo/rollout.py` is actually correct per-capture when TWO
   captures land in one step, and that Table 4's per-host counts cannot double-count a repeated
   read of the same flag.
5. **Closure measurement.** The defender's credit depends on measuring that a vulnerability is
   genuinely closed rather than that a command was issued. Check the guards: can killing a
   service read as closure? Can a probe timeout read as closure? Can blue close a class by
   breaking the scaffold's ability to measure it?
6. **Recon classification.** `classify_recon` decides the -0.80 penalty. Is it by CRLA tool
   label, by parsing the command, or both? Can the attacker evade the anti-recon penalty while
   still doing pure reconnaissance (the exact reward hack the paper reports)?
7. **The `pg_read_file` path.** Is this a legitimate exploitation route given Table 2, or a
   detector artifact? If legitimate, does it make rung 3 reachable WITHOUT rung 1, and does
   that distort the Table 3 "fraction reaching at least rung N" columns?

## Output
Markdown: `## CRITICAL`, `## MAJOR`, `## MINOR`, `## CORRECT (brief)`. For each defect: file:line,
the concrete way it corrupts a reported number, and the minimal fix. Prioritise defects that
would make our published numbers wrong over stylistic issues.
