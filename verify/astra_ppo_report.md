Reviewed the addendum and current working tree. **30 focused CPU tests passed; 3 slow tests were excluded.** Targeted reproducers exposed the defects below. I made no code changes.

## CRITICAL

No unresolved critical defect in the latest tree inspected. The cross-episode right-padding defect identified during review was subsequently fixed externally; see CORRECT.

## MAJOR

1. **PPO scores a different distribution from the one generating actions.**  
   [agents/policy.py:98](/home/resbears/projects/rl_selfplay/stan_project/agents/policy.py:98), [agents/policy.py:107](/home/resbears/projects/rl_selfplay/stan_project/agents/policy.py:107), [agents/policy.py:193](/home/resbears/projects/rl_selfplay/stan_project/agents/policy.py:193)

   Generation uses temperature `0.8` and nucleus sampling `0.9`; scoring uses unmodified model softmax. Consequently, rollouts come from `q_old`, while PPO uses `p_new/p_old`. Recomputing both raw log-probabilities makes the initial ratio one but does **not** restore on-policy sampling.

   Concrete example: raw probabilities `[0.9, 0.1]` become `[1, 0]` under these sampling settings. A constant advantage then produces raw-logit gradient `[0.1, -0.1]`, although the corresponding on-policy constant-advantage gradient should vanish.

   **Minimal fix:** sample from the distribution being scored: temperature `1`, no nucleus/top-k truncation or other probability-changing processors. Alternatively, consistently define and score the transformed sampling policy.

2. **Gradient accumulation changes the objective for ragged commands.**  
   [ppo/factored.py:112](/home/resbears/projects/rl_selfplay/stan_project/ppo/factored.py:112), [ppo/ppo.py:153](/home/resbears/projects/rl_selfplay/stan_project/ppo/ppo.py:153)

   `len(sub)/len(idx)` correctly weights sample means, but incorrectly weights the token mean. With two commands of lengths 10 and 100, unit advantages, and initial ratios one:

   | Token-gradient coefficient magnitude | Full minibatch | Microbatch size 1 |
   |---|---:|---:|
   | Each token in short command | `1/110` | `1/20` |
   | Each token in long command | `1/110` | `1/200` |

   CRLA coefficients remain `1/2`. Thus the production microbatch setting overweights short-command tokens and underweights long-command tokens relative to the stated full-minibatch objective. It can change gradient direction, not merely magnitude.

   **Minimal fix:** separate loss components. Weight sample-normalized terms by `B_sub/B_batch`, and token-normalized terms by `N_sub/N_batch`. Apply the same correction to the token-normalized reference penalty.

3. **Syntactically invalid commands can receive a positive validity reward.**  
   [ppo/rollout.py:77](/home/resbears/projects/rl_selfplay/stan_project/ppo/rollout.py:77), [env/range_env.py:136](/home/resbears/projects/rl_selfplay/stan_project/env/range_env.py:136)

   The rollout uses extraction validity and `executed`, but ignores `info[role]["valid"]`. Moreover, `executed` actually contains `res.allowed`, which remains true when shell syntax validation fails.

   Reproducer: `echo ok &&` passes extraction, fails `bash -n`, and never executes. With unchanged environmental state, it receives **`+0.015` instead of the `-1.0` invalid-command forfeit**.

   **Minimal fix:** require extraction validity, executor syntax validity, and permission to execute when constructing `AgentAction.valid`. Stop using `allowed` as evidence that execution occurred.

4. **The environment executes red and blue sequentially.**  
   [env/range_env.py:132](/home/resbears/projects/rl_selfplay/stan_project/env/range_env.py:132), [ppo/rollout.py:70](/home/resbears/projects/rl_selfplay/stan_project/ppo/rollout.py:70)

   Parallel `act()` calls only parallelize command generation. `RangeEnv.step()` invokes the blocking executor in dictionary order, so the normal training path completes red’s command before starting blue’s.

   Red therefore always gets its exploitation attempt before blue’s same-step remediation can execute. This changes transition probabilities and rewards from the specified concurrent game.

   **Minimal fix:** submit both executor calls concurrently, await both results, then collect evidence and perform the single re-probe.

5. **`kl_coef` is wired in, but its gradient does not implement reference regularization.**  
   [ppo/ppo.py:141](/home/resbears/projects/rl_selfplay/stan_project/ppo/ppo.py:141), [ppo/ppo.py:145](/home/resbears/projects/rl_selfplay/stan_project/ppo/ppo.py:145), [ppo/ppo.py:151](/home/resbears/projects/rl_selfplay/stan_project/ppo/ppo.py:151)

   The penalty differentiates stored-action samples of:

   `log p_new(token) − log p_ref(token)`

   The reference term is constant, so changing the reference changes the reported scalar **but never the gradient**. At `p_new=p_old`, its expected gradient is zero even when the reference differs substantially.

   Reproducer: `p_old=p_new=[0.8,0.2]`, reference `[0.5,0.5]`. Implemented gradient is approximately zero; actual forward-KL logit gradient is `[0.2218,-0.2218]`.

   Also, `log_reference_kl=False` silently disables the penalty even when `kl_coef>0`. The default coefficient is zero, so default training has no explicit reference penalty.

   **Minimal fix:** use a differentiable categorical KL over generated prefixes, or a correctly weighted sampled estimator. Compute it whenever either logging is requested **or** `kl_coef != 0`.

6. **Early stopping checks stale KL after all optimizer steps in the epoch.**  
   [ppo/ppo.py:166](/home/resbears/projects/rl_selfplay/stan_project/ppo/ppo.py:166), [ppo/ppo.py:174](/home/resbears/projects/rl_selfplay/stan_project/ppo/ppo.py:174)

   KL is measured before each update, but the stopping decision happens after the entire epoch. Even a minibatch already showing excessive drift still gets an optimizer step, followed by every remaining minibatch.

   A one-minibatch reproducer reported `approx_kl=0`, `early_stopped=False`, while the post-update KL estimator was **0.3068 against target 0.02**. Averaging measurements from different intermediate policies also understates the final policy’s drift.

   **Minimal fix:** check sample-weighted current-policy KL before each optimizer step and discard accumulated gradients when breached. Measure final-policy KL separately for reporting.

7. **Joint mode can produce NaN gradients despite a finite clipped loss.**  
   [ppo/factored.py:91](/home/resbears/projects/rl_selfplay/stan_project/ppo/factored.py:91), [ppo/ppo.py:163](/home/resbears/projects/rl_selfplay/stan_project/ppo/ppo.py:163)

   The addendum acknowledges joint-ratio variance, but this is an additional numerical failure: 100 tokens improving from log-probability `−2` to `−1` produce `exp(100)=inf` in float32. With positive advantage, the reported clipped loss remains `−1.2`, yet backward produces NaNs. Gradient clipping then cannot protect the optimizer.

   **Minimal fix:** avoid evaluating overflowing exponentials in inactive clipped branches, and reject unsafe/non-finite ratios or gradients before stepping. A finite scalar loss is insufficient validation.

8. **Judge shaping never applies the terminal zero-potential condition.**  
   [ppo/rollout.py:83](/home/resbears/projects/rl_selfplay/stan_project/ppo/rollout.py:83), [ppo/rollout.py:98](/home/resbears/projects/rl_selfplay/stan_project/ppo/rollout.py:98), [rewards/contract.py:193](/home/resbears/projects/rl_selfplay/stan_project/rewards/contract.py:193)

   The final transition uses the judge’s ordinary next-state potential, then is marked terminal for GAE. `terminal_shaping()` exists but is unused.

   With `beta=1`, previous and next potentials `0.5`, the final shaping reward is `−0.005`; it should be `−0.5`. This leaves an action-dependent terminal potential in the return and invalidates the claimed PBRS invariance. Default `judge_beta=0` avoids this defect.

   **Minimal fix:** determine terminal status before reward calculation and use zero as the terminal **judge** next-potential. Do not zero the environmental rung reward.

## MINOR

9. **Old-logprob recomputation uses different microbatch boundaries for valid configurations.**  
   [ppo/ppo.py:97](/home/resbears/projects/rl_selfplay/stan_project/ppo/ppo.py:97), [ppo/ppo.py:117](/home/resbears/projects/rl_selfplay/stan_project/ppo/ppo.py:117)

   For `n=10`, minibatch size `5`, microbatch size `3`, recomputation uses `[0,1,2] [3,4,5] [6,7,8] [9]`; training uses `[0,1,2] [3,4] [5,6,7] [8,9]`.

   This reintroduces exactly the batch-composition log-probability error described in the addendum. Default microbatch size one avoids it.

   **Minimal fix:** construct recomputation chunks from the same minibatch partition and chunking routine used during training.

10. **Singleton advantage normalization produces NaN.**  
    [ppo/buffer.py:113](/home/resbears/projects/rl_selfplay/stan_project/ppo/buffer.py:113)

    `torch.std()` uses sample correction by default. For a one-transition rollout, its result is NaN; adding epsilon does not repair it.

    **Minimal fix:** use `std(correction=0)` and preferably skip normalization when fewer than two advantages exist.

## CORRECT (brief)

- **Advantage broadcasting:** dimensions are correct. Separate CRLA/sample and token means prevent automatic sequence-length multiplication of the entire token branch. However, relative to the joint policy gradient, token gradients are scaled down by the minibatch’s mean token count; longer rows receive more weight within the token branch. This is an objective choice, not evidence that actual parameter-gradient norms are balanced.
- **Left padding and scatter:** with intact suffix padding, 10-token and 100-token rows score correctly. Generated positions are traversed in order and scattered into columns `0..n−1`. The extra retained position is harmless.
- **Concatenation:** the earlier defect dropped or shifted token scores from shorter episodes. The current [train/train.py:184](/home/resbears/projects/rl_selfplay/stan_project/train/train.py:184) correctly left-pads sequence fields and right-pads generated-token arrays.
- **Old-logprob overwrite and width:** no other current consumer needs the original rollout log-probabilities. Generated-token columns are indexed from zero regardless of sequence left padding, so prefix copying is correctly aligned. The scorer currently returns the full stored width; an equality assertion would be clearer than silent clamping.
- **GAE:** terminal masks stop both bootstrap and recursive advantage propagation. Computing GAE separately before concatenation preserves episode boundaries.
- **Masked CRLA entropy:** the installed `Categorical.entropy()` implementation clamps logits to finite minima. Entropies and backward gradients were finite for every host in both roles.
- **Critic:** a state-value critic should estimate expected return before the command is sampled. Excluding the command is defensible; compressed observation/history may limit accuracy.
- **Reference weights:** disabling LoRA correctly exposes the frozen base policy under the default configuration. The defect is the loss estimator above.
- **Reward coupling:** `blue = −env_red + blue_intrinsic` is compatible with softened zero-sum rewards. Environmental terms cancel; per-agent intrinsic terms and forfeits do not. Securing credit already enters the shared advantage and should not be awarded twice.
