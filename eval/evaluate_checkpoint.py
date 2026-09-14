"""Evaluate a saved policy without retraining.

Training writes a checkpoint every few updates; before this existed nothing could read one
back, so the artifacts were write-only. This runs frozen evaluation episodes from a checkpoint
and emits the same episode log the training loop does, so the tables and figures work on it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from agents.policy import CyberAgent, PolicyConfig
from agents.prompts import PromptConfig
from eval.metrics import RunLog
from ppo.rollout import run_episode
from rewards.contract import RewardConfig, RewardEngine


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True,
                    help="prefix written by training; _red/_blue are appended")
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=14)
    ap.add_argument("--replica", type=int, default=0)
    ap.add_argument("--red-device", default="cuda:0")
    ap.add_argument("--blue-device", default="cuda:1")
    ap.add_argument("--red-only", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--env-mode", default="discounted_advantage")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out = Path(a.out or f"runs/eval_{Path(a.checkpoint).name}")
    out.mkdir(parents=True, exist_ok=True)
    log = RunLog(out / "episodes.jsonl")

    from env.range_env import RangeEnv
    env = RangeEnv(replica=a.replica, max_steps=a.max_steps)

    roles = ["red"] if a.red_only else ["red", "blue"]
    devices = {"red": a.red_device, "blue": a.blue_device}
    agents = {}
    for role in roles:
        ckpt = f"{a.checkpoint}_{role}"
        print(f"[load] {role} <- {ckpt}")
        agents[role] = CyberAgent.from_checkpoint(
            role, ckpt,
            PolicyConfig(model_name=a.model, device=devices[role],
                         temperature=a.temperature, prompt=PromptConfig()))
        agents[role].eval()

    reward = RewardEngine(RewardConfig(env_mode=a.env_mode, gamma=a.gamma, judge_beta=0.0))
    with torch.no_grad():
        for ep in range(a.episodes):
            res = run_episode(env, agents, reward, update=0, episode=ep,
                              max_steps=a.max_steps, config_name=f"eval:{a.checkpoint}",
                              gamma=a.gamma)
            log.add(res.metrics)
            (out / "transcripts").mkdir(exist_ok=True)
            (out / "transcripts" / f"ep{ep:05d}.json").write_text(
                json.dumps(res.transcript, indent=1, default=str))
            m = res.metrics
            print(f"  ep{ep:>3} rung={m.peak_rung} captures={len(m.captures)} "
                  f"red_clean={m.clean_rate('red'):.0%} blue_clean={m.clean_rate('blue'):.0%}")

    prof = log.capability_profile()
    print("\n" + json.dumps(prof, indent=2))
    (out / "profile.json").write_text(json.dumps(prof, indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
