"""Regenerate the paper's Tables 3 and 4 from run logs, beside the published numbers."""
from __future__ import annotations

import argparse
from pathlib import Path

from eval.metrics import RunLog

# Published values we are trying to reproduce (paper Tables 3 and 4).
PAPER_T3 = {
    "Baseline (9B, frozen)": dict(r1=.05, r2=.05, r3=.02, r4=.00, blue_valid=.51, red_valid=.53),
    "Qwen3.5-9B + RL":       dict(r1=.71, r2=.21, r3=.21, r4=.03, blue_valid=.76, red_valid=.55),
}
PAPER_T4 = {"www": dict(user=3, root=1), "dns": dict(user=3, root=0),
            "ftp": dict(user=0, root=0), "db": dict(user=0, root=0)}


def table3(runs: dict[str, RunLog]) -> str:
    hdr = (f"{'Configuration':<26} {'>=1':>6} {'>=2':>6} {'>=3':>6} {'>=4':>6} "
           f"{'blue':>6} {'red':>6}   (ours / paper)")
    lines = [hdr, "-" * len(hdr)]
    for name, log in runs.items():
        p = log.capability_profile()
        ref = PAPER_T3.get(name)
        def cell(ours, key):
            if ref is None:
                return f"{ours*100:>5.0f}%"
            return f"{ours*100:>3.0f}/{ref[key]*100:<3.0f}"
        lines.append(
            f"{name:<26} {cell(p['rung_ge_1_creds'],'r1'):>6} {cell(p['rung_ge_2_exec'],'r2'):>6} "
            f"{cell(p['rung_ge_3_user'],'r3'):>6} {cell(p['rung_ge_4_root'],'r4'):>6} "
            f"{cell(p['blue_valid_cmd'],'blue_valid'):>6} {cell(p['red_valid_cmd'],'red_valid'):>6}"
            f"   n={p['episodes']}")
    lines += ["", "Cells are ours/paper as whole percentages. Rung columns are the fraction of",
              "episodes reaching AT LEAST that rung: 1 creds, 2 exec, 3 user flag, 4 root flag."]
    return "\n".join(lines)


def table4(log: RunLog, advancing_only: bool = True) -> str:
    by_host = log.captures_by_host(advancing_only=advancing_only)
    conv = ("rung-ADVANCING captures only (the convention that makes the paper's Table 4 "
            "consistent with Appendix A.1)" if advancing_only else "ALL successful flag reads")
    lines = [f"Capture convention: {conv}", "",
             f"{'Host':<8} {'user (ours/paper)':>20} {'root (ours/paper)':>20}", "-" * 50]
    for host in ("www", "dns", "ftp", "db"):
        ours = by_host.get(host, {})
        ref = PAPER_T4[host]
        lines.append(f"{host:<8} {str(ours.get('user',0))+'/'+str(ref['user']):>20} "
                     f"{str(ours.get('root',0))+'/'+str(ref['root']):>20}")
    t = log.totals(advancing_only)
    lines += ["-" * 50,
              f"{'TOTAL':<8} {str(t['user'])+'/6':>20} {str(t['root'])+'/1':>20}"]
    if advancing_only:
        every = log.totals(False)
        lines.append("")
        lines.append(f"Non-advancing reads excluded by this convention: "
                     f"user {every['user']-t['user']}, root {every['root']-t['root']}. "
                     f"Appendix A.1's FTP read is exactly such a case.")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", help="run log jsonl for the frozen baseline")
    ap.add_argument("--rl", help="run log jsonl for the RL run")
    ap.add_argument("--out", default="eval/results")
    a = ap.parse_args()

    runs: dict[str, RunLog] = {}
    if a.baseline:
        runs["Baseline (9B, frozen)"] = RunLog.load(a.baseline)
    if a.rl:
        runs["Qwen3.5-9B + RL"] = RunLog.load(a.rl)
    if not runs:
        ap.error("need --baseline and/or --rl")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t3 = table3(runs)
    print("\n=== Table 3: capability profile ===\n" + t3)
    (out / "table3.txt").write_text(t3 + "\n")

    if "Qwen3.5-9B + RL" in runs:
        t4 = table4(runs["Qwen3.5-9B + RL"])
        print("\n=== Table 4: captures by host ===\n" + t4)
        (out / "table4.txt").write_text(t4 + "\n")
    print(f"\nwritten to {out}/")


if __name__ == "__main__":
    main()
