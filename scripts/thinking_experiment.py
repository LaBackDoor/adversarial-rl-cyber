"""Astra's cheap experiment: does reasoning mode reproduce the paper's baseline validity?

Paper Table 3 baseline (frozen 9B, no RL): blue valid-command 51%, red ~53%.
If thinking OFF yields ~95% validity, the 51% baseline cannot reproduce and the headline
delta (51 -> 76) is unreachable. That would settle the default empirically.
"""
import argparse, collections, json, time
import torch
from agents.policy import CyberAgent, PolicyConfig
from agents.obs_encoder import Observation, HostView
from agents.prompts import PromptConfig

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--out", default="logs/thinking_experiment.json")
args = ap.parse_args()

obs = Observation(probe_text=(
    "hosts: www(up) dns(up) ftp(up) db(up)\n"
    "open ports: www 22,80  dns 22,53  ftp 21,22  db 22,5432\n"
    "access: none on all hosts\nprevious output: (none)\n"))
for h in obs.hosts:
    obs.hosts[h] = HostView(reachable=True, open_port_frac=1.0, services_healthy=1.0)

results = {}
for role in ("red", "blue"):
    for thinking in (True, False):
        cfg = PolicyConfig(device=args.device,
                           max_new_tokens=256 if thinking else 64,
                           prompt=PromptConfig(enable_thinking=thinking))
        agent = CyberAgent(role, cfg)
        valid = 0; reasons = collections.Counter(); toks = []; t0 = time.time()
        for _ in range(args.n):
            r = agent.act(obs)
            valid += r["valid"]
            toks.append(r["tokens"].numel())
            if not r["valid"]:
                reasons[r["invalid_reason"][:40]] += 1
        dt = time.time() - t0
        key = f"{role}_thinking_{'on' if thinking else 'off'}"
        results[key] = {"valid_rate": valid / args.n, "n": args.n,
                        "mean_gen_tokens": sum(toks) / len(toks),
                        "sec_per_command": dt / args.n,
                        "invalid_reasons": dict(reasons)}
        print(f"{key:<22} valid {valid/args.n:5.1%}  mean_tokens {sum(toks)/len(toks):6.1f}  "
              f"{dt/args.n:5.2f}s/cmd  {dict(reasons)}")
        del agent; torch.cuda.empty_cache()

with open(args.out, "w") as f:
    json.dump(results, f, indent=2)
print("\npaper baseline targets: blue 51%, red ~53%")
