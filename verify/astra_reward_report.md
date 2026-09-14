# Reward-composition verification report

**The paper does not determine the exact reward implementation.** It supports persistent kill-chain progress and explicitly specifies an outer intrinsic weight of \(\lambda=0.1\). However, neither H1 nor H2, as proposed, explains Appendix A.1’s numbers.

The strongest numerical finding is this effective model:

\[
\boxed{
\hat r_t=0.99P_{t+1}-P_t+0.015-1.5\,\mathbf 1[t=1]
}
\]

Here \(P_t=\mathrm{PHI}(\text{maximum rung before step }t)\). This matches all eleven reported values within \(0.005\). Crucially, **the numerical fit does not identify what supplies the offset or the first-step penalty**.

Throughout this report, residual means **reported value minus calculated value**. Values printed to two decimals cannot establish exact underlying arithmetic.

## 1. H1: telescoping on maximum rung

**VERDICT: UNDERDETERMINED as an exact environmental-reward equation; strongly supported as the intended kill-chain accounting.**

Table 1 explicitly says environmental reward is “telescoped,” with successive rung advancement preventing repeated exploitation from earning the same reward. Section 5 defines episode rung as the highest demonstrated compromise. These support:

\[
m_{t+1}=\max(m_t,\text{new evidence rung}),\qquad
\Delta P_t=P(m_{t+1})-P(m_t).
\]

They do **not** establish that \(\Delta P_t\) is the entire reported environmental scalar: Table 1 also includes defender securing and service availability. [Table 1](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:253), [episode-rung definition](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:324)

| Step(s) | Maximum-rung potential transition | \(\Delta P\) | Reported \(r\) | Residual |
|---|---:|---:|---:|---:|
| 1 | \(0\to0\) | 0.00 | −1.48 | −1.48 |
| 2 | \(0\to0.5\) | 0.50 | +0.51 | +0.01 |
| 3–5 | \(0.5\to0.5\) | 0.00 | +0.01 | +0.01 |
| 6 | \(0.5\to3.5\) | 3.00 | +2.98 | −0.02 |
| 7–10 | \(3.5\to3.5\) | 0.00 | −0.02 | −0.02 |
| 11 | \(3.5\to8\) | 4.50 | +4.43 | −0.07 |

Thus, **\(r=\Delta P\) alone is refuted by the displayed trajectory**.

### Maximum-ever versus previous-command evidence

If rung were recomputed solely from each command’s output, step 7 would drop from user-flag evidence to rung 0 or 1, giving approximately \(-3.5\) or \(-3.0\). Step 9 would then regain approximately \(+3.5\). Neither appears.

Step 9 also supports a **global episode maximum**, rather than independently paying rung 3 on each host: its purported second user flag produces no substantial reward.

Two qualifications matter:

- A “previous-state rung” that already retains historical accomplishments is mathematically equivalent to a maximum-ever rung. The paper cannot distinguish those internal representations.
- **A.1’s FTP capture conflicts with Table 4, which reports zero FTP user flags.** A.1 therefore supports the intended interpretation but is not an unquestionable execution log. [A.1](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:682), [Table 4](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:360)

Appendix A.2 shows reconnaissance after credentials and a user flag, consistent with retaining accomplishments. But it contains **no numerical rewards**, so it cannot independently discriminate telescoping formulas. It also establishes that defender changes occur concurrently and can affect attacker reward without appearing in attacker command annotations. [A.2](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:714)

## 2. H2: intrinsic scaling

**VERDICT: CONFIRMED for the documented outer weight; UNDERDETERMINED for its inclusion in A.1. The proposed explanation of \(+0.01\) is insufficient.**

Section 3.2 states:

\[
r_{\mathrm{total}}
=
r_{\mathrm{LLM/env}}
+\beta\bigl(\gamma\Psi(s')-\Psi(s)\bigr)
+0.1r_{\mathrm{int}}.
\]

I use \(\Psi\) for the judge potential to distinguish it from the tabulated rung potential \(P\). The paper uses \(\Phi\) for both, which does not establish that they are the same function. [Section 3.2](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:213)

The intrinsic block places **all its listed components**, including reconnaissance, repetition, invalid syntax and timeout, under \(\lambda=0.1\).

If active components add:

\[
0.1(0.15+0.10)=0.025.
\]

For an otherwise unchanged environment, that predicts \(+0.025\), with residual:

\[
0.01-0.025=-0.015.
\]

Rounding cannot turn \(0.025\) into \(0.01\). An additional term or a different logging channel is required.

“Apply \(\lambda\) to the sum” and “apply the same \(\lambda\) separately to every component” are equivalent:

\[
\lambda\sum_j c_j=\sum_j\lambda c_j.
\]

What remains unknown is whether components actually add independently, whether some override others, and whether clipping or multiplication occurs. Applying \(\lambda\) only to bonuses while leaving timeout unscaled is **not the literal reading of Table 1**.

There is an especially consequential labeling issue: **A.1 calls its numbers “per-step telescoped environmental reward,” while Appendix B explicitly plots “total reward.”** Therefore, inferring intrinsic bonuses from A.1 already assumes that its label is incomplete or inaccurate. [A.1 introduction](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:652), [Appendix B](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:786)

## 3. The numerical structure behind the reward clusters

**VERDICT: CONFIRMED as a compact fit; UNDERDETERMINED as the actual mechanism.**

Assume, provisionally, that steps 2–11 follow an affine transition rule:

\[
r_t=aP_{t+1}-bP_t+c.
\]

The two stationary clusters give:

\[
0.5(a-b)+c=0.01,
\]
\[
3.5(a-b)+c=-0.02.
\]

Therefore:

\[
a-b=-0.01,\qquad c=0.015.
\]

Step 2 then gives:

\[
0.5a+0.015=0.51
\quad\Rightarrow\quad
a=0.99,\ b=1.
\]

This predicts:

| Step(s) | Calculation | Prediction | Reported | Residual |
|---|---|---:|---:|---:|
| 2 | \(0.99(0.5)-0+0.015\) | +0.510 | +0.51 | 0 |
| 3–5 | \(0.99(0.5)-0.5+0.015\) | +0.010 | +0.01 | 0 |
| 6 | \(0.99(3.5)-0.5+0.015\) | +2.980 | +2.98 | 0 |
| 7–10 | \(0.99(3.5)-3.5+0.015\) | −0.020 | −0.02 | 0 |
| 11 | \(0.99(8)-3.5+0.015\) | +4.435 | +4.43 | −0.005 |

**The small-reward sign changes exactly when the retained rung increases.** Discounted potential differences naturally produce this behavior: remaining at a positive potential incurs \(-(1-\gamma)P\).

This fit is substantially more explanatory than assigning separate execution penalties to steps 7–10. But \(c=0.015\) is an **effective offset**, not proof of a validity bonus.

### An alternative with no intrinsic offset at all

Define a combined environmental advantage:

\[
A_t=P_t-C_t+0.4D_t,
\]

where \(C_t\) measures defender securing and \(D_t\) counts unavailable required services.

Suppose, only as a reconstruction witness:

- \(C_t=1.5\) after each displayed step;
- \(D_t=0\);
- the previous advantage used at the first transition is zero;
- the logged reward is \(0.99A_{t+1}-A_t\).

Then:

| Step(s) | Advantage transition | Calculated reward |
|---|---|---:|
| 1 | \(0\to-1.5\) | −1.485 |
| 2 | \(-1.5\to-1.0\) | +0.510 |
| 3–5 | \(-1.0\to-1.0\) | +0.010 |
| 6 | \(-1.0\to2.0\) | +2.980 |
| 7–10 | \(2.0\to2.0\) | −0.020 |
| 11 | \(2.0\to6.5\) | +4.435 |

This reproduces **the entire trajectory** to the displayed precision without timeout or command-quality rewards.

The offset arises because:

\[
\gamma(P'-C)-(P-C)
=
\gamma P'-P+(1-\gamma)C.
\]

With \(\gamma=0.99\) and \(C=1.5\), the final term is \(+0.015\).

This is not proof that three vulnerabilities were closed. Neither \(C=1.5\) nor the initial reward accumulator is supplied. The initial transition could represent real defender progress or an initialization artifact. **It is a concrete counterexample to identifying \(+0.015\) as intrinsic reward and \(-1.48\) as timeout.**

Rounding also prevents exact parameter recovery. Both \(-1.485\) and \(4.435\) lie at half-cent boundaries; decimal rounding rules and floating-point evaluation can change their printed values. For example, the same shifted-advantage model with \(\gamma=0.9898\) rounds to every reported number without either tie. Therefore \(\gamma=0.99\) is a compelling candidate, not a recovered constant.

## 4. H3: what produces step 1’s \(-1.48\)?

**VERDICT: UNDERDETERMINED. The literal anti-reconnaissance rule does not explain it.**

I checked the PDF table: the timeout entry really is **“−1.5×”**. The multiplication operand is missing; this is not merely a text-extraction substitution.

The following ranking prioritizes explanatory coverage and consistency with the paper, not numerical probabilities.

| Rank | Candidate | Arithmetic / residual | Assessment |
|---|---|---|---|
| 1 | **Discounted combined advantage, including defender state or an initial baseline** | \(0.99(-1.5)-0=-1.485\); residual \(+0.005\) | Explains all eleven values with one transition rule. Consistent with A.1’s environmental label and Table 1’s defender coupling. Hidden securing state and initialization remain unverified. |
| 2 | **Reward-version or annotation mismatch** | No unique numerical prediction | The paper describes extensive reward revisions. A.1’s environmental label, its anti-recon explanation, the no-op, and the FTP-count discrepancy make imperfect reporting a serious possibility. This explains inconsistency, not the original arithmetic. |
| 3 | **Unscaled additive timeout** | \(-1.5+0.1(0.15)=-1.485\); residual \(+0.005\) | Strong isolated numerical match. But no timeout is reported, the table locates timeout inside the intrinsic block, and the trailing multiplication sign remains unexplained. |
| 4 | **Another penalty outside \(\lambda\), or ordinary defender-progress subtraction** | A \(-1.5\) charge plus \(+0.015\) gives \(-1.485\). Three \(0.5\) securing credits could supply that charge. | Possible, especially because A.1 omits blue actions. A first-scan penalty of this size would require a different rule from Table 1. |
| 5 | **LLM-judge PBRS** | With otherwise \(+0.025\), needs \(\beta(\gamma\Psi'-\Psi)=-1.505\) | Numerically unrestricted without judge scores and \(\beta\). Possible but non-identifying. Rung-only PBRS gives zero for \(0\to0\), so that narrower explanation fails. |
| 6 | **Uniform per-step cost** | With \(+0.025\), cost \(1.505\) gives exactly \(-1.48\). It would also predict \(-1.48\) at unchanged clean steps, missing \(+0.01\) by \(1.49\). | Refuted as a standalone explanation across the trajectory. A smaller cost can adjust an offset but cannot explain step 1. |
| 7 | **Invalid-command forfeit alone** | \(-1.0\); residual \(-0.48\) | Wrong magnitude, with no demonstrated parse failure. The forfeit replaces terms rather than adding to them. Extra PBRS could supply the difference, but would introduce another unknown. |
| 8 | **Literal Table 1 anti-reconnaissance penalty alone** | Valid and clean: \(0.025-0.08=-0.055\); residual \(-1.425\). Even unscaled: \(0.025-0.8=-0.775\); residual \(-0.705\). | Wrong magnitude even if triggered. Under fresh, agent-only episode history, the first command also fails the stated trigger. |

The anti-recon trigger is not absolutely impossible if recent-scan history persists across episodes or includes scaffold probes. Neither behavior is documented. Such possibilities repair the **trigger**, not the magnitude.

Likewise, \(-1.485\) does not universally “round to \(-1.48\).” Decimal ties-to-even does; other rounding rules or floating-point expression order may not. The timeout arithmetic fits the rounding boundary, not a uniquely diagnostic cent.

### What zero-sum coupling does—and does not—establish

Defender securing can reduce attacker environmental advantage. That is supported. It does **not** follow that one should subtract the defender’s complete total reward, including its intrinsic bonuses, from the attacker’s total. The paper explicitly says rewards were softened away from exact zero-sum to encourage valid commands. [Table 1 caption](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:274), [Changes from Proposal](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:585)

Appendix B’s approximate zero-sum curves cannot recover the coupling order, timeout scaling, or per-step components. Its baseline mean \(+0.02\) is compatible with several mixtures; it is not evidence that every safe command earns exactly \(+0.02\).

## 5. Why steps 7–10 agree despite different execution outcomes

**VERDICT: exit status alone is REFUTED as the explanation; discounted retained state is the strongest common explanation.**

The initial classification needs correction:

- Step 5 is described as a **misfire**, so its clean exit is not established.
- Step 7 has a failing SQL operation followed by `|| true`. A failing inner operation can therefore produce a clean shell exit.
- Step 8 explicitly reports `rc=2`, but nonzero execution status does not itself prove that the bridge rejected the generated command as syntactically invalid.
- Step 9 is described as successful.
- Step 10 provides no executable command, but the paper does not disclose whether the scaffold rejected it, substituted a valid no-op, or merely logged environmental reward.

Under the fitted state rule:

\[
r_{\text{stationary}}=0.015-0.01P,
\]

so:

\[
P=0.5\Rightarrow +0.01,\qquad
P=3.5\Rightarrow -0.02.
\]

Under the equivalent shifted-advantage model, the same values arise with **no command-dependent term**:

\[
-0.01(-1)=+0.01,\qquad -0.01(2)=-0.02.
\]

If A.1 reports environmental reward as stated, differing intrinsic totals need not appear in its numbers. If A.1 instead reports total reward, equal values require missing bonuses, compensating terms, preprocessing behavior, rounding coincidences, or inaccurate annotations.

Step 10 is particularly informative: a literal invalid-command override would produce \(-1\), not \(-0.02\), absent additional shaping. Thus A.1 cannot simultaneously be treated as a complete total-reward log and an exact record of the forfeit predicate.

### PBRS must not be counted twice

The fitted expression \(\gamma P'-P\) does not justify adding that expression on top of \(\Delta P\).

For example, at step 6:

\[
\underbrace{(3.5-0.5)}_{\text{base}}
+
\underbrace{(0.99\cdot3.5-0.5)}_{\text{rung PBRS}}
+0.015
=5.98,
\]

which overshoots the reported \(2.98\) by \(3.00\).

Section 3.2 describes a separate **judge potential**. Its unknown values can absorb arbitrary residuals, so invoking it cannot establish an exact decomposition.

## IMPLEMENTATION CONTRACT

**Use a documented baseline as the default, with a separately named discounted-advantage alternative. Neither should be represented as an exact recovered implementation.**

I favor the documented baseline because it preserves the explicit component boundaries without manufacturing a timeout, an initial \(-1.5\), or a universal \(+0.015\). The discounted-advantage alternative is essential because it explains A.1 substantially better.

The following is specification pseudocode, not implementation code. Defaults that the paper does not supply are explicitly reproduction choices.

```text
DEFAULT CONFIGURATION

rung_values = [0.0, 0.5, 1.5, 3.5, 8.0]
rung_memory = episode_global_max

environment_mode = difference
initial_advantage = observed_reset_state

lambda = 0.1
intrinsic_aggregation = additive
timeout_mode = additive_inside_intrinsic
timeout_amount = 1.5                 # provisional interpretation of "−1.5×"

judge_beta = 0                       # rules-only default; judge not specified
gamma = 0.99                        # provisional; also use for PPO/PBRS

closure_weight[class] = 0.5          # provisional; configurable within stated range
service_down_weight = 0.4
securing_scope = vulnerability_class
service_guardrail_mode = state_difference

recent_window = 2 preceding agent commands  # provisional definition of "recent"
history_scope = current episode, agent commands only
invalid_forfeit = enabled
forfeit_scope = environment_plus_intrinsic
missing_command = invalid
forfeit_ends_episode = false


AT RESET

maximum_rung = 0
clear each agent's command history

C = sum closure_weight[v] × observed_closed_class[v]
D = number of unavailable required services
previous_advantage = rung_values[0] - C + 0.4 × D

If judge shaping is enabled:
    retain each agent's judge potential for the reset observation


AFTER EACH JOINT TRANSITION

evidence_rung = highest verified rung in actual attacker execution output
    User/root flag evidence requires the actual corresponding flag secret.
    Target execution evidence must concern a target, not the attacker container.

maximum_rung = max(maximum_rung, evidence_rung)

C = sum closure_weight[v] × observed_closed_class_after[v]
D = number of unavailable required services after the transition
advantage = rung_values[maximum_rung] - C + 0.4 × D

environment_red = advantage - previous_advantage
environment_blue = -environment_red

For each agent i:

    valid = an executable command was extracted and accepted by the parser

    intrinsic = 0.15 if valid, otherwise -0.75

    If valid and execution completed without timeout with shell exit code 0:
        intrinsic += 0.10

    If the command is a reconnaissance tool reuse
       and at least two preceding commands in the recent window were scans:
        intrinsic -= 0.80

    If this exact extracted command occurred earlier in this episode:
        intrinsic -= 0.50

    If execution exceeded the command time limit:
        intrinsic -= 1.50

    shaping = 0
    If judge shaping is enabled:
        next_potential = judge potential of the resulting observation
        On true terminal states, default next_potential to zero
        shaping = judge_beta ×
                  (gamma × next_potential - previous_judge_potential[i])

    environment_plus_intrinsic = environment[i] + lambda × intrinsic

    If not valid and invalid_forfeit is enabled:
        environment_plus_intrinsic = -1.0

    total[i] = environment_plus_intrinsic + shaping

    Record environment, every intrinsic component, shaping,
    forfeit decision, final total, and execution metadata separately

previous_advantage = advantage
Update judge potentials and command histories
Return both agents' unrounded totals
```

A closed-class indicator should reflect measured closure of that class, rather than awarding credit merely because a removal or hardening command was issued. Under this default, defender securing is already included in the shared advantage; **do not award it again when computing blue reward**.

The required alternative changes the environmental calculation to:

```text
environment_mode = discounted_advantage

environment_red = gamma × advantage - previous_advantage
environment_blue = -environment_red
```

Expose initial advantage separately as `observed_reset_state` versus `zero`. The alternative reproduces A.1’s numerical pattern **if** the hidden post-step securing offset is \(1.5\) and the initial previous advantage is zero. Those conditions must be checked against state records, not hardcoded to force the example.

The default’s known limitation is explicit: an unchanged, valid, clean step earns \(+0.025\) with shaping disabled, so it does **not** reproduce A.1’s \(+0.01/-0.02\) clusters.

## UNRESOLVED

| Configuration or missing evidence | Recommended default | Alternative requiring evaluation |
|---|---|---|
| **Environmental transition arithmetic** | Undiscounted difference of combined advantage | Discounted advantage, initially \(\gamma=0.99\) |
| **Initial advantage accumulator** | Actual reset-state advantage | Zero initialization; essential to the full-trajectory reconstruction above |
| **A.1 reward channel** | Treat its label as environmental; log all components separately | Total, shaped environmental, or pre-forfeit reward |
| **Judge use and potential identity** | Separate judge potential; \(\beta=0\) in a declared rules-only reproduction | Actual judge model, prompt, outputs, scale and \(\beta\); do not silently substitute rung potential |
| **Timeout “−1.5×”** | Provisional additive \(-1.5\) inside intrinsic | Unscaled additive penalty, or multiplication with an explicitly supplied operand |
| **Intrinsic composition** | Add active components, then apply \(\lambda\) once | Component gates, clipping, multipliers, or overrides |
| **Invalid-command handling** | Missing/unparseable command forfeits env + intrinsic; no automatic episode termination | No-op substitution; full-total override; different invalidity predicate or termination behavior |
| **Recon history and trigger** | Episode-local agent history; two preceding commands | Longer windows, tool-specific counting, cross-episode history, scaffold-probe inclusion |
| **Defender securing** | Measured state difference, once per vulnerability class; provisional \(0.5\) weights | Exact class weights, per-host scope, cumulative closure events, or recurring state rewards |
| **Service-down guardrail** | Difference in outage state | Penalty every unavailable step |
| **Terminal potential treatment** | Zero judge potential at true terminal states | Retained terminal potential or different truncation handling |
| **Reward version / credential bonus** | Keep Table 1’s rung-1 potential \(0.5\); no extra leak bonus | A configuration reflecting §5.2’s bonus removal, once its relationship to the ladder is clarified |
| **Additional step/recon penalties** | None beyond the table | Version-specific penalties only when independently evidenced |

The genuinely missing evidence is the **reward source/configuration used at update 4, initial and per-step combined potentials, concurrent blue transitions, execution metadata, judge outputs, and the identity of the logged reward field**. Without those, the defensible conclusion is an identified family of compatible formulas—not an exact recovered reward function.
