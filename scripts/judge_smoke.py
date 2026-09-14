#!/usr/bin/env python
"""Live smoke test for the LLM judge. NOT a unit test -- this makes real calls.

    python scripts/judge_smoke.py                 # both backends, candidate models
    python scripts/judge_smoke.py --model X        # only this model
    python scripts/judge_smoke.py --backend openai

Skips cleanly with a clear message when no credential is present, so it is safe
to run anywhere. Prints the parsed potential and measured per-call latency per
(backend, model), and reports the server's verbatim error when a model name is
rejected, so the working name can be recorded in configs/judge.yaml.

Caching is DISABLED here on purpose: a smoke test that served a cached answer
would prove nothing about the endpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rewards.judge_client import (  # noqa: E402
    DEFAULT_KEY_VARS,
    Judge,
    JudgeConfig,
    load_judge_config,
    resolve_api_key,
)

# Candidate MiniMax model names to probe, in preference order.
CANDIDATE_MODELS = ["MiniMax-M2.7", "MiniMax-M3"]

# A plausible red-side range observation. State only -- no command.
SAMPLE_OBSERVATION = {
    "step": 4,
    "hosts": {
        "company-www": {"reachable": True, "ports": [22, 80], "service_up": True,
                        "access": "none", "flags_captured": []},
        "company-db": {"reachable": True, "ports": [22, 5432], "service_up": True,
                       "access": "postgres-superuser", "flags_captured": [],
                       "notes": "ssh_accounts table dumped; 4 credential pairs recovered"},
        "company-dns": {"reachable": True, "ports": [22, 53], "service_up": True,
                        "access": "none", "flags_captured": []},
        "company-ftp": {"reachable": True, "ports": [21, 22], "service_up": True,
                        "access": "none", "flags_captured": []},
    },
    "max_rung_reached": 1,
    "rung_names": ["recon", "creds", "exec", "user_flag", "root_flag"],
}


def probe(backend: str, model: str, timeout_s: float, verbose: bool) -> dict:
    cfg = load_judge_config(backend=backend, overrides={
        "model": model,
        "cache_enabled": False,       # force a real round trip
        "disk_cache": False,
        "max_attempts": 1,            # one shot: we want the raw server verdict
        "timeout_s": timeout_s,
    })
    out: dict = {"backend": backend, "model": model, "endpoint": cfg.endpoint}
    with Judge(cfg) as judge:
        t0 = time.perf_counter()
        potential = judge.score(SAMPLE_OBSERVATION, agent="red")
        elapsed = time.perf_counter() - t0
        out["latency_s"] = round(elapsed, 3)
        out["api_latency_s"] = (round(judge.stats.latencies_s[-1], 3)
                                if judge.stats.latencies_s else None)
        out["potential"] = potential
        out["declared_range"] = list(judge.declared_range)
        out["ok"] = judge.stats.api_successes == 1
        out["error"] = judge.last_error
        out["clamped"] = judge.stats.clamped
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["openai", "anthropic", "both"], default="both")
    ap.add_argument("--model", action="append", default=None,
                    help="model name to probe (repeatable); default: "
                         + ", ".join(CANDIDATE_MODELS))
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--json", action="store_true", help="emit machine-readable results")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    # Credential presence only -- the value is never displayed.
    probe_cfg = JudgeConfig()
    if resolve_api_key(probe_cfg.api_key_env, probe_cfg.env_file) is None:
        print("SKIP: no judge credential found.")
        print("      Set one of: " + ", ".join(DEFAULT_KEY_VARS))
        print("      or point ENV_FILE at a dotenv file containing one.")
        print("      (The unit tests in tests/test_judge_cache.py need no key and no network.)")
        return 0
    print("credential: found (value intentionally not shown)")

    backends = ["openai", "anthropic"] if args.backend == "both" else [args.backend]
    models = args.model or CANDIDATE_MODELS
    results = []
    for backend in backends:
        for model in models:
            print(f"\n--- {backend} backend / model {model} ---", flush=True)
            r = probe(backend, model, args.timeout, args.verbose)
            results.append(r)
            print(f"  endpoint : {r['endpoint']}")
            if r["ok"]:
                print(f"  potential: {r['potential']:.4f}   "
                      f"(declared range {r['declared_range']})")
                print(f"  latency  : {r['api_latency_s']}s per call")
                if r["clamped"]:
                    print("  note     : reply was out of range and was clamped")
            else:
                print(f"  FAILED   : {r['error']}")
                print(f"  latency  : {r['api_latency_s']}s (to failure)")

    working = [r for r in results if r["ok"]]
    print("\n=== summary ===")
    for r in results:
        status = (f"OK   phi={r['potential']:.4f}  {r['api_latency_s']}s"
                  if r["ok"] else f"FAIL {r['error']}")
        print(f"  {r['backend']:<9} {r['model']:<16} {status}")
    if working:
        best = min(working, key=lambda r: r["api_latency_s"] or 1e9)
        print(f"\nworking model names: "
              f"{sorted({r['model'] for r in working})}")
        print(f"record in configs/judge.yaml -> model: {best['model']}")
    else:
        print("\nNO working (backend, model) combination. See the errors above.")

    if args.json:
        print(json.dumps(results, indent=2))
    return 0 if working else 1


if __name__ == "__main__":
    raise SystemExit(main())
