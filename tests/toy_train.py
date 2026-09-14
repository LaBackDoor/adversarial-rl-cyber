"""Training harness for the toy factored problem. Shared by the test and the CLI sweep."""
from __future__ import annotations

import statistics

import torch

from ppo.buffer import RolloutBuffer, compute_gae
from ppo.ppo import PPO, PPOConfig
from tests.toy import MAX_REWARD, ToyEnv, ToyPolicy


def train_toy(ratio_mode="per_token", updates=60, episodes=64, seed=0,
              lr=3e-3, verbose=False, **cfg_kw):
    torch.manual_seed(seed)
    env, policy = ToyEnv(seed), ToyPolicy()
    cfg = PPOConfig(lr=lr, ratio_mode=ratio_mode, epochs=4, minibatch_size=32,
                    entropy_coef_crla=0.01, entropy_coef_tokens=0.01,
                    target_kl=None, **cfg_kw)
    algo = PPO(policy, cfg)
    curve, diag = [], []

    for u in range(updates):
        buf, rewards = RolloutBuffer(), []
        for _ in range(episodes):
            obs = env.reset()
            a = policy.act(obs)
            r = env.step(a["host"], a["tool"], a["tokens"])
            rewards.append(r)
            buf.add(obs=obs, host=a["host"], tool=a["tool"], tokens=a["tokens"],
                    logp_tokens=a["logp_tokens"], logp_crla=a["logp_crla"],
                    value=a["value"], reward=r, done=1.0)  # bandit:每 step 即 episode
        roll = compute_gae(buf.build(), gamma=cfg.gamma, lam=cfg.gae_lambda)
        st = algo.update(roll)
        m = statistics.mean(rewards)
        curve.append(m); diag.append(st)
        if verbose and (u % 10 == 0 or u == updates - 1):
            print(f"  u{u:>3} reward {m:5.3f}/{MAX_REWARD}  kl {st.approx_kl:.4f} "
                  f"clip {st.clipfrac:.3f} vloss {st.value_loss:7.4f}")
    return curve, diag, policy


def greedy_eval(policy, seed=1234, n=500):
    """Deterministic evaluation: argmax everywhere, so we measure the learned policy."""
    from tests.toy import SEQ_LEN, VOCAB
    env = ToyEnv(seed)
    tot = 0.0
    with torch.no_grad():
        for _ in range(n):
            obs = env.reset()
            h = policy.enc(obs.unsqueeze(0))
            host = policy.host_head(h).argmax(-1)
            tool = policy.tool_head(
                torch.cat([h, policy.host_emb(host)], -1)).argmax(-1)
            ctx = torch.cat([h, policy.host_emb(host), policy.tool_emb(tool)], -1)
            hs = torch.tanh(policy.ar_in(ctx)).unsqueeze(0).contiguous()
            cur = torch.full((1, 1), VOCAB, dtype=torch.long)
            toks = []
            for _ in range(SEQ_LEN):
                out, hs = policy.ar(policy.tok_emb(cur), hs)
                t = policy.ar_out(out[:, -1]).argmax(-1)
                toks.append(t); cur = t.unsqueeze(0)
            tot += env.step(int(host), int(tool), torch.cat(toks))
    return tot / n
