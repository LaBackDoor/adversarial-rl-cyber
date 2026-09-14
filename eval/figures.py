"""Regenerate Figures 3-7 from run logs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.metrics import RunLog

RUNG_TICKS = ["0: recon", "1: creds", "2: exec", "3: user", "4: root"]


def _finish(ax, fig, path, xlabel="Training update"):
    ax.set_xlabel(xlabel); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  wrote {path}")


def figure3(rl: RunLog, out: Path):
    """Flag captures per training update."""
    s = rl.series()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.bar([u - .18 for u in s["update"]], s["user_flags"], width=.36, label="User flags (rung 3)")
    ax.bar([u + .18 for u in s["update"]], s["root_flags"], width=.36, label="Root flags (rung 4)")
    ax.set_ylabel("Flag captures"); ax.set_title("Figure 3: flag captures per update", fontsize=9)
    _finish(ax, fig, out / "figure3_flag_captures.png")


def figure4(rl: RunLog, baseline: RunLog | None, out: Path):
    """Peak kill-chain rung per update - the clearest learning-progression view."""
    s = rl.series()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(s["update"], s["peak_rung"], marker="o", ms=3, label="Qwen3.5-9B + RL")
    if baseline and baseline.episodes:
        m = sum(e.peak_rung for e in baseline.episodes) / len(baseline.episodes)
        ax.axhline(m, ls=":", color="gray", label=f"Baseline (no RL), mean {m:.2f}")
    ax.set_yticks(range(5)); ax.set_yticklabels(RUNG_TICKS, fontsize=7)
    ax.set_ylabel("Peak rung"); ax.set_title("Figure 4: peak kill-chain rung per update", fontsize=9)
    _finish(ax, fig, out / "figure4_peak_rung.png")


def figure5(rl: RunLog, baseline: RunLog | None, out: Path):
    """Valid-command rate - the paper's headline defender metric."""
    s = rl.series()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(s["update"], [v * 100 for v in s["blue_valid"]], marker="o", ms=3, label="Blue (RL)")
    ax.plot(s["update"], [v * 100 for v in s["red_valid"]], marker="s", ms=3, label="Red (RL)")
    if baseline:
        ax.axhline(baseline.valid_command_rate("blue") * 100, ls=":", color="tab:blue",
                   label="Blue baseline")
        ax.axhline(baseline.valid_command_rate("red") * 100, ls=":", color="tab:orange",
                   label="Red baseline")
    ax.set_ylim(0, 100); ax.set_ylabel("Valid command rate (%)")
    ax.set_title("Figure 5: fraction of commands that parse and execute cleanly", fontsize=9)
    _finish(ax, fig, out / "figure5_valid_rate.png")


def figure6(rl: RunLog, baseline: RunLog | None, out: Path):
    """Mean reward. Expected to sit BELOW baseline for the better agent - see spec 7.4."""
    s = rl.series()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(s["update"], s["red_reward"], marker="o", ms=3, label="Red (RL)")
    ax.plot(s["update"], s["blue_reward"], marker="s", ms=3, label="Blue (RL)")
    if baseline and baseline.episodes:
        n = len(baseline.episodes)
        ax.axhline(sum(e.red_reward for e in baseline.episodes) / n, ls=":", color="tab:blue",
                   label="Red baseline")
        ax.axhline(sum(e.blue_reward for e in baseline.episodes) / n, ls=":", color="tab:orange",
                   label="Blue baseline")
    ax.set_ylabel("Mean total reward")
    ax.set_title("Figure 6: mean reward (NOT a capability metric - see Fig 3/4)", fontsize=9)
    _finish(ax, fig, out / "figure6_mean_reward.png")


def figure7(diag_path: Path | None, out: Path):
    """PPO optimisation diagnostics: value loss, mean KL, |policy loss|."""
    if not diag_path or not Path(diag_path).exists():
        print("  (skipping figure 7: no ppo diagnostics log)")
        return
    import json
    rows = [json.loads(l) for l in Path(diag_path).read_text().splitlines() if l.strip()]
    if not rows:
        return
    u = [r["update"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    vl = "red_value_loss" if any("red_value_loss" in r for r in rows) else "value_loss"
    ax.plot(u, [r.get(vl, 0) for r in rows], marker="o", ms=3, label="Value loss")
    kl_key = "red_ref_kl" if any("red_ref_kl" in r for r in rows) else "approx_kl"
    ax.plot(u, [r.get(kl_key, 0) for r in rows], marker="s", ms=3,
            label="Mean KL to reference")
    pl = "red_policy_loss" if any("red_policy_loss" in r for r in rows) else "policy_loss"
    ax.plot(u, [abs(r.get(pl, 0)) for r in rows], marker="^", ms=3, label="|Policy loss|")
    ax.set_ylabel("Value"); ax.set_title("Figure 7: PPO optimisation diagnostics", fontsize=9)
    _finish(ax, fig, out / "figure7_ppo_diagnostics.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--diagnostics")
    ap.add_argument("--out", default="eval/results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rl = RunLog.load(a.rl)
    base = RunLog.load(a.baseline) if a.baseline else None
    print("generating figures:")
    figure3(rl, out); figure4(rl, base, out); figure5(rl, base, out)
    figure6(rl, base, out); figure7(a.diagnostics, out)


if __name__ == "__main__":
    main()
