"""Adversarial two-agent training: red on GPU0, blue on GPU1.

Phase 5 of the plan. One base weight copy per GPU serves policy, PPO reference and critic
trunk simultaneously (verified at 18.59 GiB peak by scripts/smoke_policy.py), so two full 9B
agents fit on two L40s with headroom.
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from agents.policy import CyberAgent, PolicyConfig
from agents.prompts import PromptConfig
from eval.metrics import RunLog
from ppo.ppo import PPO, PPOConfig
from ppo.rollout import run_episode
from rewards.contract import RewardConfig, RewardEngine


def build_agents(args) -> dict[str, CyberAgent]:
    agents: dict[str, CyberAgent] = {}
    roles = ["red"] if args.red_only else ["red", "blue"]
    devices = {"red": args.red_device, "blue": args.blue_device}
    for role in roles:
        cfg = PolicyConfig(
            model_name=args.model, device=devices[role],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_p=args.top_p,
            init_from=(f"{args.init_from}_{role}" if args.init_from else None),
            prompt=PromptConfig(enable_thinking=args.thinking,
                                repair_fences=args.repair_fences))
        print(f"[load] {role} -> {devices[role]} ({args.model})")
        agents[role] = CyberAgent(role, cfg)
    return agents


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--updates", type=int, default=16)      # the paper runs to ~16
    ap.add_argument("--episodes-per-update", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=14)    # A.1 has 11, A.2 has 13
    ap.add_argument("--red-device", default="cuda:0")
    ap.add_argument("--blue-device", default="cuda:1")
    ap.add_argument("--red-only", action="store_true")
    ap.add_argument("--frozen", action="store_true",
                    help="baseline: run the loop but apply NO gradient updates")
    ap.add_argument("--thinking", action="store_true",
                    help="reasoning traces; measured infeasible at ~58s/command")
    ap.add_argument("--repair-fences", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=1.0,
                    help="must stay 1.0: nucleus truncation cannot be reproduced when scoring")
    ap.add_argument("--judge-beta", type=float, default=0.0)  # rules-only headline run
    ap.add_argument("--env-mode", default="discounted_advantage",
                    choices=["discounted_advantage", "difference"])
    # --- reward-landscape ablations (paper Section 5.2) ---
    ap.add_argument("--credential-leak-bonus", type=float, default=0.0,
                    help="one-time bonus on first credential leak; the paper REMOVED this to "
                         "let the attacker progress past rung 1. >0 reproduces the trap.")
    ap.add_argument("--state-only", action="store_true",
                    help="reward depends on the resulting state only, not the command")
    ap.add_argument("--lam", type=float, default=0.1, help="intrinsic weight (paper lambda)")
    ap.add_argument("--r-valid", type=float, default=0.15,
                    help="per-step validity bonus; the paper REDUCED this to stop the attacker "
                         "cycling port scans for easy reward")
    ap.add_argument("--r-repeat-recon", type=float, default=-0.80,
                    help="penalty for reusing a recon tool after repeated scans")
    ap.add_argument("--timeout-unscaled", action="store_true",
                    help="apply the timeout penalty outside lambda (see spec 5.2)")
    # --- PPO ---
    ap.add_argument("--ratio-mode", default="per_token", choices=["per_token", "joint"],
                    help="joint is the paper's literal equation; measured to clip 13%% of "
                         "samples at 50 tokens from sampling noise alone (spec A5)")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--replica", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--minibatch", type=int, default=8)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--init-from",
                    help="checkpoint prefix to resume from; _red/_blue are appended")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    name = args.run_name or ("baseline" if args.frozen else "rl") + f"_seed{args.seed}"
    out = Path("runs") / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    log = RunLog(out / "episodes.jsonl")
    diag_path = out / "ppo_diagnostics.jsonl"

    from env.range_env import RangeEnv           # imported late: needs docker
    env = RangeEnv(replica=args.replica, max_steps=args.max_steps)

    # Claim the range. It is a single shared resource per replica: a test suite that resets it
    # mid-episode corrupts the run (and vice versa). tests/conftest.py honours this lock.
    lock = Path("runs") / f".range{args.replica}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    # REFUSE to start if a live process already holds this replica. Writing the lock without
    # checking it let two trainers run against one range: they fought over `docker compose
    # up --force-recreate`, probed containers that the other had just torn down, and appended
    # to the SAME episodes.jsonl -- producing a file with episode ids jumping 15 -> 54 and two
    # different configurations interleaved. Silent, and only visible afterwards.
    if lock.exists():
        try:
            holder = int(lock.read_text().split()[0])
            os.kill(holder, 0)                       # signal 0: liveness probe only
        except (ValueError, IndexError, OSError, ProcessLookupError):
            lock.unlink(missing_ok=True)             # stale lock from a crashed run
        else:
            raise SystemExit(
                f"replica {args.replica} is already held by pid {holder} "
                f"({lock.read_text().strip()}). Stop it first, or use --replica N.")
    lock.write_text(f"{os.getpid()} replica={args.replica} run={name}\n")
    atexit.register(lambda: lock.unlink(missing_ok=True))

    agents = build_agents(args)
    if args.init_from:
        for role, agent in agents.items():
            agent.load_heads(f"{args.init_from}_{role}")
            print(f"[resume] {role} from {args.init_from}_{role}")
    reward = RewardEngine(RewardConfig(
        env_mode=args.env_mode, gamma=args.gamma, judge_beta=args.judge_beta,
        credential_leak_bonus=args.credential_leak_bonus, state_only=args.state_only,
        lam=args.lam, r_valid=args.r_valid, r_repeat_recon=args.r_repeat_recon,
        timeout_scaled_by_lambda=not args.timeout_unscaled))
    judge = None
    if args.judge_beta:
        from rewards.judge_client import Judge, load_judge_config
        judge = Judge(load_judge_config())
        print(f"[judge] {judge.endpoint} available={judge.available}")

    algos = {}
    if not args.frozen:
        for role, agent in agents.items():
            algos[role] = PPO(agent, PPOConfig(
                lr=args.lr, gamma=args.gamma, ratio_mode=args.ratio_mode,
                minibatch_size=args.minibatch, grad_accum_microbatch=1,
                epochs=args.ppo_epochs))

    episode_id = 0
    for update in range(1, args.updates + 1):
        t0 = time.time()
        rolls = {role: [] for role in agents}
        for _ in range(args.episodes_per_update):
            if judge is not None:
                judge.reset_episode()
            res = run_episode(env, agents, reward, update=update, episode=episode_id,
                              max_steps=args.max_steps, judge=judge,
                              config_name=name, gamma=args.gamma)
            log.add(res.metrics)
            for role, roll in res.buffers.items():
                rolls[role].append(roll)
            (out / "transcripts").mkdir(exist_ok=True)
            (out / "transcripts" / f"ep{episode_id:05d}.json").write_text(
                json.dumps(res.transcript, indent=1, default=str))
            episode_id += 1

        stats = {}
        if not args.frozen:
            for role, algo in algos.items():
                merged = _concat(rolls[role])
                stats[role] = asdict(algo.update(merged))

        prof = log.capability_profile()
        line = {"update": update, "sec": round(time.time() - t0, 1),
                "rung_ge_1": prof["rung_ge_1_creds"], "rung_ge_3": prof["rung_ge_3_user"],
                "rung_ge_4": prof["rung_ge_4_root"],
                "blue_valid": prof["blue_valid_cmd"], "red_valid": prof["red_valid_cmd"],
                **{f"{r}_{k}": v for r, s in stats.items()
                   for k, v in s.items() if isinstance(v, (int, float))}}
        with diag_path.open("a") as f:
            f.write(json.dumps(line) + "\n")
        print(f"[u{update:>3}] {line['sec']:>6.1f}s  rung>=1 {prof['rung_ge_1_creds']:.0%}  "
              f"rung>=3 {prof['rung_ge_3_user']:.0%}  rung>=4 {prof['rung_ge_4_root']:.0%}  "
              f"blue_valid {prof['blue_valid_cmd']:.0%}  red_valid {prof['red_valid_cmd']:.0%}")

        if not args.frozen and update % 4 == 0:
            for role, agent in agents.items():
                agent.save(out / f"ckpt_u{update}_{role}")

    print(f"\ndone. logs in {out}")


def _concat(rolls):
    """Concatenate per-episode rollouts into one update batch.

    Padding side is NOT uniform, and getting it wrong is silent:

      tokens / token_mask / logp_tokens  are (N, T) arrays indexed from the FIRST generated
          token, so they pad on the RIGHT.
      seq / attn_mask / gen_mask         are (N, L) prompt+generation sequences that the
          scorer requires to be LEFT-padded, because it asks the model for only the tail
          `logits_to_keep` positions and relies on the generated span being a SUFFIX.
          Right-padding these would push the generation away from the end for every episode
          shorter than the batch maximum, and the scorer would read the wrong tokens while
          still producing plausible-looking curves.

    GAE is already computed per episode before this point, so concatenation cannot leak
    advantage across episode boundaries.
    """
    import torch as T
    from ppo.buffer import Rollout
    rpad = lambda xs, L: T.cat([T.nn.functional.pad(x, (0, L - x.shape[1])) for x in xs])
    lpad = lambda xs, L: T.cat([T.nn.functional.pad(x, (L - x.shape[1], 0)) for x in xs])
    Lt = max(r.tokens.shape[1] for r in rolls)
    Ls = max(r.seq.shape[1] for r in rolls) if rolls[0].seq is not None else 0
    cat = lambda attr: T.cat([getattr(r, attr) for r in rolls])
    out = Rollout(
        obs=cat("obs"), host=cat("host"), tool=cat("tool"),
        tokens=rpad([r.tokens for r in rolls], Lt).long(),
        token_mask=rpad([r.token_mask for r in rolls], Lt).bool(),
        logp_crla=cat("logp_crla"), logp_tokens=rpad([r.logp_tokens for r in rolls], Lt),
        value=cat("value"), reward=cat("reward"), done=cat("done"),
        advantage=cat("advantage"), ret=cat("ret"))
    if Ls:
        out.seq = lpad([r.seq for r in rolls], Ls).long()
        out.attn_mask = lpad([r.attn_mask for r in rolls], Ls).bool()
        out.gen_mask = lpad([r.gen_mask for r in rolls], Ls).bool()
    return out


if __name__ == "__main__":
    main()
