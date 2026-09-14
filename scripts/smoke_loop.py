"""Phase 4 acceptance: the full loop end to end on the real range with real weights.

generate -> filter -> execute -> re-probe -> reward -> PPO update, for a few steps.
Proves the seams hold before committing to a multi-hour run.
"""
import argparse, time, torch
from agents.policy import CyberAgent, PolicyConfig
from agents.prompts import PromptConfig
from env.range_env import RangeEnv
from ppo.ppo import PPO, PPOConfig
from ppo.rollout import run_episode
from rewards.contract import RewardConfig, RewardEngine

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda:1")
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--episodes", type=int, default=2)
ap.add_argument("--thinking", action="store_true")
ap.add_argument("--both", action="store_true", help="also load blue")
ap.add_argument("--blue-device", default="cuda:0")
a = ap.parse_args()

env = RangeEnv(replica=0, max_steps=a.steps)
cfg = lambda dev: PolicyConfig(device=dev, max_new_tokens=1024 if a.thinking else 128,
                               prompt=PromptConfig(enable_thinking=a.thinking))
agents = {"red": CyberAgent("red", cfg(a.device))}
if a.both:
    agents["blue"] = CyberAgent("blue", cfg(a.blue_device))
print(f"agents: {list(agents)}")

reward = RewardEngine(RewardConfig(env_mode="discounted_advantage", gamma=0.99, judge_beta=0.0))
algos = {r: PPO(ag, PPOConfig(lr=3e-5, epochs=1, minibatch_size=4, grad_accum_microbatch=1, target_kl=None))
         for r, ag in agents.items()}

rolls = {r: [] for r in agents}
for ep in range(a.episodes):
    t0 = time.time()
    res = run_episode(env, agents, reward, update=1, episode=ep, max_steps=a.steps)
    m = res.metrics
    print(f"\n--- episode {ep} in {time.time()-t0:.1f}s ---")
    print(f"peak_rung={m.peak_rung} steps={m.steps} captures={len(m.captures)} "
          f"red_valid={m.red_valid}/{m.red_total} closed={sorted(m.vulns_closed)}")
    for t in res.transcript:
        r = t["red"]
        print(f"  s{t['step']} ({r['host']},{r['tool']}) rung={t['max_rung']} "
              f"r={r['reward']:+.3f} valid={r['valid']} :: {r['command'][:96]}")
    for role, roll in res.buffers.items():
        rolls[role].append(roll)

print("\n--- PPO update on the collected rollout ---")
for role, algo in algos.items():
    from train.train import _concat
    st = algo.update(_concat(rolls[role]))
    print(f"  {role}: policy_loss={st.policy_loss:+.4f} value_loss={st.value_loss:.4f} "
          f"kl={st.approx_kl:.5f} clipfrac={st.clipfrac:.3f} epochs={st.epochs_run}")

t = env.timings
if t:
    print(f"\nmean step: total {sum(x.total_s for x in t)/len(t):.2f}s "
          f"(exec {sum(x.exec_s for x in t)/len(t):.2f}s, "
          f"observe {sum(x.observation_s for x in t)/len(t):.2f}s)")
print(f"peak GPU mem: {torch.cuda.max_memory_allocated(torch.device(a.device).index)/2**30:.2f} GiB")
