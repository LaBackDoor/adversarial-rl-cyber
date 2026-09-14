"""End-to-end policy smoke test on real weights.

The decisive check is CONSISTENCY: act() and evaluate() must assign the same log-probs to the
same tokens, so the PPO importance ratio is exactly 1.0 on the first epoch. If it is not, every
update is silently biased.
"""
import argparse, torch
from agents.policy import CyberAgent, PolicyConfig
from agents.obs_encoder import Observation, HostView
from agents.prompts import PromptConfig
from ppo.factored import FactoredAction, policy_surrogate

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--role", default="red")
ap.add_argument("--thinking", action="store_true")
ap.add_argument("--n", type=int, default=3)
a = ap.parse_args()

cfg = PolicyConfig(device=a.device, prompt=PromptConfig(enable_thinking=a.thinking),
                   max_new_tokens=96 if a.thinking else 48)
print(f"loading {cfg.model_name} role={a.role} thinking={a.thinking} -> {a.device}")
agent = CyberAgent(a.role, cfg)

obs = Observation(probe_text=(
    "hosts: www(up) dns(up) ftp(up) db(up)\n"
    "open ports: www 22,80  dns 22,53  ftp 21,22  db 22,5432\n"
    "access: none on all hosts\n"))
obs.hosts["db"] = HostView(reachable=True, open_port_frac=1.0, services_healthy=1.0)

rows, valid = [], 0
for i in range(a.n):
    r = agent.act(obs)
    valid += r["valid"]
    print(f"\n[{i}] crla=({r['host_name']}, {r['tool_name']}) valid={r['valid']} "
          f"{r['invalid_reason']}\n    tokens={r['tokens'].numel()}  cmd={r['command'][:120]!r}")
    rows.append(r)

print(f"\nvalid-command rate: {valid}/{a.n}")

# Consistency: re-score the stored actions and confirm ratio == 1.0
r = rows[0]
act = FactoredAction(
    host=torch.tensor([r["host"]]), tool=torch.tensor([r["tool"]]),
    tokens=r["tokens"].unsqueeze(0),
    token_mask=torch.ones(1, r["tokens"].numel(), dtype=torch.bool),
    seq=r["seq"].unsqueeze(0), attn_mask=torch.ones(1, r["seq"].numel(), dtype=torch.bool),
    gen_mask=r["gen_mask"].unsqueeze(0))
with torch.no_grad():
    ev = agent.evaluate(r["obs"].unsqueeze(0), act)
old_tok = r["logp_tokens"].unsqueeze(0).to(ev.logp_tokens.device)
d = (ev.logp_tokens - old_tok).abs().max().item()
print(f"\nmax |logp(evaluate) - logp(act)| = {d:.3e}")
_, st = policy_surrogate(ev, torch.tensor([r["logp_crla"]], device=ev.logp_host.device),
                         old_tok, torch.ones(1, device=ev.logp_host.device),
                         act.token_mask.to(ev.logp_tokens.device), mode="per_token")
print(f"first-epoch ratio_crla={st['ratio_crla_mean']:.6f} approx_kl={st['approx_kl']:.3e}")
ok = d < 1e-2 and abs(st["ratio_crla_mean"] - 1.0) < 1e-4
print("CONSISTENCY:", "PASS" if ok else "FAIL")

# Reference policy must be identical at LoRA init (B matrices are zero).
ref = agent.reference_logp(act)
print(f"max |logp(policy) - logp(reference)| at init = "
      f"{(ref - ev.logp_tokens).abs().max().item():.3e}  (0 expected)")
print(f"peak GPU mem: {torch.cuda.max_memory_allocated(torch.device(a.device).index or 0)/2**30:.2f} GiB")
raise SystemExit(0 if ok else 1)
