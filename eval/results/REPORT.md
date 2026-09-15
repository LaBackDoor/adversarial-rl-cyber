# Reproduction report

Wu & Ho, *Augmenting Cybersecurity Capabilities with Adversarial RL and Autoregressive Action Parameterization in Small LLMs* (CS224R).

Episodes: baseline 128, RL 128. The paper's own figures imply roughly 30 episodes per configuration (6 user flags at 21%, 1 root flag at 3%), so these estimates are tighter than the paper's.


## Table 3 - capability profile

| metric | paper baseline | ours | paper RL | ours | verdict (RL) |
|---|---|---|---|---|---|
| rung >=1 (creds) | 5% | 2% | 71% | 18% | DIVERGES |
| rung >=2 (exec) | 5% | 2% | 21% | 18% | MATCH |
| rung >=3 (user flag) | 2% | 2% | 21% | 18% | MATCH |
| rung >=4 (root flag) | 0% | 0% | 3% | 0% | MATCH |
| blue valid cmd | 51% | 40% | 76% | 44% | DIVERGES |
| red valid cmd | 53% | 33% | 55% | 38% | DIVERGES |

*valid cmd* is the paper's own definition: commands that parse AND execute cleanly (Figure 5). Parse-rate alone, reported for reference: baseline blue 93% / red 97%, RL blue 99% / red 99%.


## Table 4 - captures by host
```
Capture convention: rung-ADVANCING captures only (the convention that makes the paper's Table 4 consistent with Appendix A.1)

Host        user (ours/paper)    root (ours/paper)
--------------------------------------------------
www                       1/3                  0/1
dns                       0/3                  0/0
ftp                      22/0                  0/0
db                        0/0                  0/0
--------------------------------------------------
TOTAL                    23/6                  0/1

Non-advancing reads excluded by this convention: user 9, root 0. Appendix A.1's FTP read is exactly such a case.
```


## Did the headline claim reproduce?

- [x] RL attacker reaches credential theft far more often than baseline
- [x] RL attacker captures user flags more often than baseline
- [ ] Only the RL configuration ever reaches a root flag
- [x] Defender command reliability improves under RL
- [ ] Mean reward does NOT track capability (paper's own caveat)

## Quantities the paper quotes in prose

- First ROOT flag at update: ours never (paper: update 4). Baseline: never (paper: never).
- First USER flag at update: ours 4, baseline 3.
- Mean peak rung: baseline 0.05 (paper 0.11), RL 0.54.
- Run totals: RL 23 user / 0 root (paper 6 and 1); baseline 2 user / 0 root (paper 1 and 0).

## Caveats that change how these numbers should be read

1. The paper's reward arithmetic is underdetermined: two different models reproduce all of Appendix A.1 to the printed precision. See spec section 5.2.
2. Reasoning mode is OFF, by measurement (68.8% of generations still truncate mid-thought at a 1024-token budget, 58 s/command). See addendum A1.
3. `per_token` PPO ratios rather than the paper's single joint ratio, which clips 13% of samples at 50 tokens from sampling noise alone. See addendum A5.
4. Table 4 contradicts Appendix A.1; capture count and rung advancement are logged separately. See spec section 7.
5. Single run per configuration, as in the paper. These are point estimates.


Mean reward: baseline red -0.016 / blue -0.056; RL red +0.029 / blue -0.021.
