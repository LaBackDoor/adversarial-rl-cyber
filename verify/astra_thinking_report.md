**Recommendation: use chat-template thinking ON provisionally. Confidence about the authors’ actual setting is low.** This preserves the checkpoint’s documented default; it does not establish that thinking caused the reported validity rates. [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-9B#quickstart)

**Evidence assessment**

| Evidence | Verification judgment |
|---|---|
| A.1 step 10 emits reasoning | Weak support for ON. Disabling thinking changes the prompt prefix; it does **not** make explanatory prose impossible. Raw completion can also produce prose. |
| Short shell commands throughout the appendices | Establishes the intended action format, not generation length. These are edited command trajectories, not complete model-output logs. |
| Malformed syntax, unterminated quotes, markdown openings | Supports a fragile extraction path: perhaps first-line selection, newline stopping, or truncated generation. A leading ` ```bash ` can become the entire attempted command. This argues against silently repairing fences, but does not identify thinking mode. |
| Switch to instruction-tuned models; system and agent prompt portions | Modestly favors chat templating. Instruction-tuned weights can still receive raw text, so raw completion remains plausible. |
| Blue 51%→76%; red 53%→55% | **Not evidence that half the outputs were reasoning or syntactically invalid.** Figure 5 counts commands that both parse **and execute cleanly**. Wrong credentials, paths, services, and command arguments can lower this metric with thinking OFF. |

Sources: [appendix trajectories](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:650), [training/scaffolding discussion](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:491), [Figure 5 definition](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:429).

ON therefore wins as the least-assumptive checkpoint configuration, not through identification from the paper. OFF could increase baseline reliability and shrink the blue improvement, but that remains an empirical hypothesis. **Do not select a setting merely because it produces approximately 51%.**

**RL consequences**

These follow from the reproduction’s proposed token-level objective:

| Setting | PPO credit assignment and wall-clock | KL and behavioral risk |
|---|---|---|
| **Thinking ON** | One environment advantage trains reasoning, delimiters, and command tokens. This gives weak attribution to the decisive command. Long traces increase generation and update costs; summed losses give longer responses more weight, while averaging can dilute command-token influence. | Suppressing reasoning or closing it earlier changes the policy relative to its reference. A small mean token KL can conceal meaningful changes at delimiters. RL may primarily learn to reach a command before the token limit. |
| **Thinking OFF** | Shorter sampled actions concentrate learning on command construction and reduce rollout cost. | Policy and reference using the **same OFF prompt** start aligned; disabling thinking does not itself incur KL. Formatting improvement remains possible, but reasoning suppression offers less opportunity. |
| **Raw completion** | Output length and formatting become less predictable; training may spend substantial effort learning response boundaries. | The reference must receive the identical raw prompt. Low KL can preserve an unreliable completion distribution. |

Retain **all sampled tokens** for PPO and reference scoring, including reasoning and generated closing delimiters; exclude template-provided tokens. Extracting a command for execution does not justify discarding its sampled prefix from the policy objective. Log reasoning length, truncation, command reliability, and cyber outcomes separately.

**Command extraction and scoring**

For ON, recommend the **first nonblank final-answer line after the reasoning block closes** as the sole command candidate. Allow compound shell commands on that line. Do not search reasoning for executable snippets, skip explanatory lines to find something usable, repair quotes, or unwrap markdown fences. An unclosed reasoning block or absent final command means no action was supplied.

This is an explicit reconstruction assumption. The paper does not disclose its parser.

There is a concrete local problem: [the extractor](/home/resbears/projects/rl_selfplay/stan_project/agents/extract.py:26) expects an opening `<think>` in generated text, although the template already supplied it, and repairs fences. Parsing must preserve the prompt’s initial reasoning state and delimiter information before the comparison is trustworthy.

Under [our current contract](/home/resbears/projects/rl_selfplay/stan_project/rewards/contract.py:187), reasoning-only output has `valid=False`, receives the **−1.0 forfeit** with headline `judge_beta=0`, and consumes a turn without ending the episode. It does not earn command-quality bonuses.

**A.1’s −0.02 does not overturn that contract.** The appendix explicitly labels its numbers *environmental reward*. Environmental −0.02 can coexist with total −1.0. Moreover, [the stationary-state witness](/home/resbears/projects/rl_selfplay/stan_project/tests/test_reward_appendix_a1.py:55) explicitly disables intrinsic rewards and forfeits; it cannot identify their original predicates.

If −0.02 were proven to be the **total**, it would imply an exempt no-op or bypassed penalties. It would not establish `valid=True`: that would also trigger our validity bonus. Environmental-only no-op treatment should therefore remain a separately declared compatibility alternative.

## DECISION

- **Default:** `policy.generation_mode = chat_thinking`, mapping to `enable_thinking=True`, consistently for baseline, training, evaluation, and reference.
- **Alternatives:** `chat_direct` maps to `enable_thinking=False`; `raw_completion` bypasses chat templating.
- **Cheap discriminator:** freeze the checkpoint and compare all three modes on the same representative red/blue observations and host/tool selections. Use identical sampling settings and two preregistered token budgets, such as 64 and 1,024. Start with 50 samples per role per mode. Record reasoning-only/truncated outputs, fences, syntax validity, clean execution in reset range snapshots, and latency. Reparse saved outputs with a literal first-line extractor to test the markdown clue.

If ON produces overwhelmingly truncated reasoning while another mode produces approximately 51%/53% clean execution with the reported failure types, refute ON as the working default. If ON behaves comparably and OFF starts substantially higher, retain ON. This tests configuration plausibility; reproducing 76%/55% still requires training, and matching rates cannot prove the authors’ historical setting.
