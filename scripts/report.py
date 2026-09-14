"""Produce the full reproduction report: our numbers beside the paper's, with caveats.

Deliberately blunt. If a number does not reproduce, this says so.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.metrics import RunLog
from eval.tables import PAPER_T3, PAPER_T4, table3, table4


def _pct(x): return f"{100*x:.0f}%"


def verdict(ours: float, paper: float, tol: float = 0.10) -> str:
    d = abs(ours - paper)
    if d <= tol / 2:
        return "MATCH"
    if d <= tol:
        return "close"
    return "DIVERGES" if ours < paper else "exceeds"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--rl", required=True)
    ap.add_argument("--out", default="eval/results/REPORT.md")
    a = ap.parse_args()

    base, rl = RunLog.load(a.baseline), RunLog.load(a.rl)
    bp, rp = base.capability_profile(), rl.capability_profile()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)

    L: list[str] = []
    add = L.append
    add("# Reproduction report\n")
    add("Wu & Ho, *Augmenting Cybersecurity Capabilities with Adversarial RL and "
        "Autoregressive Action Parameterization in Small LLMs* (CS224R).\n")
    add(f"Episodes: baseline {bp['episodes']}, RL {rp['episodes']}. "
        "The paper's own figures imply roughly 30 episodes per configuration "
        "(6 user flags at 21%, 1 root flag at 3%), so these estimates are tighter than "
        "the paper's.\n")

    add("\n## Table 3 - capability profile\n")
    add("| metric | paper baseline | ours | paper RL | ours | verdict (RL) |")
    add("|---|---|---|---|---|---|")
    rows = [("rung >=1 (creds)", "r1", "rung_ge_1_creds"),
            ("rung >=2 (exec)", "r2", "rung_ge_2_exec"),
            ("rung >=3 (user flag)", "r3", "rung_ge_3_user"),
            ("rung >=4 (root flag)", "r4", "rung_ge_4_root"),
            ("blue valid cmd", "blue_valid", "blue_valid_cmd"),
            ("red valid cmd", "red_valid", "red_valid_cmd")]
    for label, pk, ok in rows:
        pb = PAPER_T3["Baseline (9B, frozen)"][pk]
        pr = PAPER_T3["Qwen3.5-9B + RL"][pk]
        add(f"| {label} | {_pct(pb)} | {_pct(bp[ok])} | {_pct(pr)} | {_pct(rp[ok])} "
            f"| {verdict(rp[ok], pr)} |")

    add("\n*valid cmd* is the paper's own definition: commands that parse AND execute cleanly "
        "(Figure 5). Parse-rate alone, reported for reference: "
        f"baseline blue {_pct(bp['blue_parse_rate'])} / red {_pct(bp['red_parse_rate'])}, "
        f"RL blue {_pct(rp['blue_parse_rate'])} / red {_pct(rp['red_parse_rate'])}.\n")

    add("\n## Table 4 - captures by host\n```")
    add(table4(rl))
    add("```\n")

    add("\n## Did the headline claim reproduce?\n")
    claims = [
        ("RL attacker reaches credential theft far more often than baseline",
         rp["rung_ge_1_creds"] > bp["rung_ge_1_creds"] * 3),
        ("RL attacker captures user flags more often than baseline",
         rp["rung_ge_3_user"] > bp["rung_ge_3_user"]),
        ("Only the RL configuration ever reaches a root flag",
         rp["rung_ge_4_root"] > 0 and bp["rung_ge_4_root"] == 0),
        ("Defender command reliability improves under RL",
         rp["blue_valid_cmd"] > bp["blue_valid_cmd"]),
        ("Mean reward does NOT track capability (paper's own caveat)",
         rp["mean_red_reward"] <= bp["mean_red_reward"]),
    ]
    for text, ok in claims:
        add(f"- [{'x' if ok else ' '}] {text}")

    add("\n## Quantities the paper quotes in prose\n")
    fr_rl, fr_b = rl.first_capture_update("root"), base.first_capture_update("root")
    fu_rl, fu_b = rl.first_capture_update("user"), base.first_capture_update("user")
    add(f"- First ROOT flag at update: ours {fr_rl if fr_rl is not None else 'never'} "
        f"(paper: update 4). Baseline: {fr_b if fr_b is not None else 'never'} (paper: never).")
    add(f"- First USER flag at update: ours {fu_rl if fu_rl is not None else 'never'}, "
        f"baseline {fu_b if fu_b is not None else 'never'}.")
    add(f"- Mean peak rung: baseline {base.mean_peak_rung():.2f} (paper 0.11), "
        f"RL {rl.mean_peak_rung():.2f}.")
    t_rl = rl.totals(); t_b = base.totals()
    add(f"- Run totals: RL {t_rl['user']} user / {t_rl['root']} root "
        f"(paper 6 and 1); baseline {t_b['user']} user / {t_b['root']} root "
        f"(paper 1 and 0).")

    add("\n## Caveats that change how these numbers should be read\n")
    add("1. The paper's reward arithmetic is underdetermined: two different models reproduce "
        "all of Appendix A.1 to the printed precision. See spec section 5.2.")
    add("2. Reasoning mode is OFF, by measurement (68.8% of generations still truncate "
        "mid-thought at a 1024-token budget, 58 s/command). See addendum A1.")
    add("3. `per_token` PPO ratios rather than the paper's single joint ratio, which clips "
        "13% of samples at 50 tokens from sampling noise alone. See addendum A5.")
    add("4. Table 4 contradicts Appendix A.1; capture count and rung advancement are logged "
        "separately. See spec section 7.")
    add("5. Single run per configuration, as in the paper. These are point estimates.")

    add(f"\n\nMean reward: baseline red {bp['mean_red_reward']:+.3f} / "
        f"blue {bp['mean_blue_reward']:+.3f}; RL red {rp['mean_red_reward']:+.3f} / "
        f"blue {rp['mean_blue_reward']:+.3f}.")

    text = "\n".join(L)
    out.write_text(text + "\n")
    print(text)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
