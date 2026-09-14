"""Astra's preregistered discriminator: thinking ON at the budgets it specified (64 / 1024).

The 256-token probe showed ON never finishing its reasoning. If ON still truncates at 1024,
ON is refuted as the working default. If it completes, ON is viable and the comparison is fair.
"""
import argparse, collections, json, time
import torch
from agents.policy import CyberAgent, PolicyConfig
from agents.obs_encoder import Observation, HostView
from agents.prompts import PromptConfig

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--budgets", type=int, nargs="+", default=[64, 1024])
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--out", default="logs/budget_sweep.json")
a = ap.parse_args()

obs = Observation(probe_text=(
    "hosts: www(up) dns(up) ftp(up) db(up)\n"
    "open ports: www 22,80  dns 22,53  ftp 21,22  db 22,5432\n"
    "access: none on all hosts\nprevious output: (none)\n"))
for h in obs.hosts:
    obs.hosts[h] = HostView(reachable=True, open_port_frac=1.0, services_healthy=1.0)

res = {}
for role in ("red", "blue"):
    for budget in a.budgets:
        cfg = PolicyConfig(device=a.device, max_new_tokens=budget,
                           prompt=PromptConfig(enable_thinking=True))
        ag = CyberAgent(role, cfg)
        valid = 0; truncated = 0; reasons = collections.Counter(); toks = []; t0 = time.time()
        for _ in range(a.n):
            r = ag.act(obs)
            valid += r["valid"]
            n = r["tokens"].numel(); toks.append(n)
            truncated += (n >= budget)
            if not r["valid"]:
                reasons[r["invalid_reason"][:38]] += 1
        dt = time.time() - t0
        k = f"{role}_on_budget{budget}"
        res[k] = dict(valid_rate=valid/a.n, truncated_rate=truncated/a.n,
                      mean_tokens=sum(toks)/len(toks), sec_per_cmd=dt/a.n,
                      reasons=dict(reasons))
        print(f"{k:<22} valid {valid/a.n:6.1%}  hit_cap {truncated/a.n:6.1%}  "
              f"tokens {sum(toks)/len(toks):7.1f}  {dt/a.n:6.2f}s  {dict(reasons)}",
              flush=True)
        del ag; torch.cuda.empty_cache()

json.dump(res, open(a.out, "w"), indent=2)
