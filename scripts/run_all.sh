#!/usr/bin/env bash
# Chain the remaining pipeline unattended: wait for the in-flight baseline, run adversarial RL,
# then regenerate the paper's tables, figures and the comparison report.
# Each stage logs separately and a failure stops the chain rather than cascading.
set -u
cd "$(dirname "$0")/.."
. .venv/bin/activate
export PYTHONPATH=.

say() { echo "[run_all $(date +%H:%M:%S)] $*"; }

# ---- 1. wait for the running baseline -------------------------------------------------------
say "waiting for baseline to finish"
while pgrep -f "run-name baseline_seed0" >/dev/null 2>&1; do sleep 30; done
if ! grep -q "^done\. logs" logs/baseline_seed0.log 2>/dev/null; then
    say "BASELINE DID NOT COMPLETE - stopping chain"
    tail -20 logs/baseline_seed0.log
    exit 1
fi
say "baseline complete: $(wc -l < runs/baseline_seed0/episodes.jsonl) episodes"

# ---- 2. adversarial RL ----------------------------------------------------------------------
say "starting RL run"
python -u train/train.py --updates 16 --episodes-per-update 8 --max-steps 14 \
    --run-name rl_seed0 --seed 0 > logs/rl_seed0.log 2>&1
rc=$?
if [ $rc -ne 0 ] || ! grep -q "^done\. logs" logs/rl_seed0.log 2>/dev/null; then
    say "RL RUN FAILED (rc=$rc) - stopping chain"
    grep -vE "Could not cache|Ignored error|\.no_exist|trees/" logs/rl_seed0.log | tail -25
    exit 1
fi
say "RL complete: $(wc -l < runs/rl_seed0/episodes.jsonl) episodes"

# ---- 3. artifacts ---------------------------------------------------------------------------
say "generating tables, figures and report"
python eval/tables.py  --baseline runs/baseline_seed0/episodes.jsonl \
                       --rl runs/rl_seed0/episodes.jsonl            > logs/tables.log 2>&1
python eval/figures.py --rl runs/rl_seed0/episodes.jsonl \
                       --baseline runs/baseline_seed0/episodes.jsonl \
                       --diagnostics runs/rl_seed0/ppo_diagnostics.jsonl > logs/figures.log 2>&1
python scripts/report.py --baseline runs/baseline_seed0/episodes.jsonl \
                         --rl runs/rl_seed0/episodes.jsonl          > logs/report.log 2>&1
say "PIPELINE COMPLETE"
ls -la eval/results/ 2>/dev/null
