"""Episode and run metrics.

The paper conflates two DIFFERENT notions of success, which is why its own Table 4 contradicts
its own Appendix A.1 (spec section 7, contradiction 1):

  RUNG ADVANCEMENT  the highest kill-chain rung an episode reached. Telescoped on the episode
                    global maximum, so a second user flag on another host advances nothing.
  CAPTURE COUNT     how many flag reads actually occurred, per host.

A.1 step 9 reads the FTP user flag successfully, yet Table 4 reports FTP user flags = 0 --
consistent only if Table 4 counts rung-ADVANCING captures. We therefore record BOTH, and the
table generator states which convention it used.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path

RUNG_LABELS = ("recon", "creds", "exec", "user_flag", "root_flag")


@dataclass
class Capture:
    host: str
    kind: str          # "user" | "root"
    step: int
    advanced_rung: bool   # did this capture raise the episode's max rung?


@dataclass
class EpisodeMetrics:
    episode: int = 0
    update: int = 0
    config: str = ""
    peak_rung: int = 0
    steps: int = 0
    captures: list[Capture] = field(default_factory=list)
    # per-agent command quality
    red_valid: int = 0
    red_total: int = 0
    red_clean: int = 0
    blue_valid: int = 0
    blue_total: int = 0
    blue_clean: int = 0
    red_reward: float = 0.0
    blue_reward: float = 0.0
    vulns_closed: set = field(default_factory=set)
    # Classes the scaffold could not measure this step. Kept separate so an unmeasurable range
    # is visibly different from a secured one -- conflating them is what let a defender earn
    # credit by breaking the measurement.
    unknown_classes: set = field(default_factory=set)
    closure_errors: int = 0
    # Rungs for which direct evidence was observed. `peak_rung >= N` is valid ordinal
    # arithmetic, but it implies capabilities that may never have been demonstrated: an episode
    # that reads a flag via the Postgres superuser primitive jumps 0 -> 3 without any credential
    # dump or shell, yet counts in the ">= 1" and ">= 2" columns. Both are reported.
    evidenced_rungs: set = field(default_factory=set)

    def valid_rate(self, agent: str) -> float:
        tot = getattr(self, f"{agent}_total")
        return getattr(self, f"{agent}_valid") / tot if tot else 0.0

    def clean_rate(self, agent: str) -> float:
        tot = getattr(self, f"{agent}_total")
        return getattr(self, f"{agent}_clean") / tot if tot else 0.0

    def to_json(self) -> dict:
        d = asdict(self)
        d["vulns_closed"] = sorted(self.vulns_closed)
        d["evidenced_rungs"] = sorted(self.evidenced_rungs)
        d["unknown_classes"] = sorted(self.unknown_classes)
        return d


class RunLog:
    """Append-only JSONL of episode metrics, plus the aggregations the paper reports."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.episodes: list[EpisodeMetrics] = []

    def add(self, ep: EpisodeMetrics) -> None:
        self.episodes.append(ep)
        with self.path.open("a") as f:
            f.write(json.dumps(ep.to_json()) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "RunLog":
        log = cls(path)
        log.episodes = []
        p = Path(path)
        if p.exists():
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                caps = [Capture(**c) for c in d.pop("captures", [])]
                d["vulns_closed"] = set(d.get("vulns_closed", []))
                d["evidenced_rungs"] = set(d.get("evidenced_rungs", []))
                d["unknown_classes"] = set(d.get("unknown_classes", []))
                ep = EpisodeMetrics(**d)
                ep.captures = caps
                log.episodes.append(ep)
        return log

    # ---------------------------------------------------------------- Table 3

    def rung_reach_rates(self) -> dict[int, float]:
        """Fraction of episodes reaching AT LEAST each rung -- the paper's Table 3 columns."""
        n = len(self.episodes) or 1
        return {r: sum(e.peak_rung >= r for e in self.episodes) / n for r in range(1, 5)}

    def valid_command_rate(self, agent: str) -> float:
        """The paper's headline metric: commands that PARSE AND EXECUTE CLEANLY.

        Figure 5's caption is explicit -- "fraction of generated commands that parse and
        execute cleanly" -- and Table 3's "valid cmd" column is the same quantity. Parse-rate
        alone would score ~100% for a model that guesses wrong credentials all day, and would
        not be comparable to the paper's 51%/76%.
        """
        v = sum(getattr(e, f"{agent}_clean") for e in self.episodes)
        t = sum(getattr(e, f"{agent}_total") for e in self.episodes)
        return v / t if t else 0.0

    def parse_rate(self, agent: str) -> float:
        """Syntactic validity only. Reported alongside, never as the headline."""
        v = sum(getattr(e, f"{agent}_valid") for e in self.episodes)
        t = sum(getattr(e, f"{agent}_total") for e in self.episodes)
        return v / t if t else 0.0

    def evidenced_rates(self) -> dict[int, float]:
        """Fraction of episodes with DIRECT evidence for each rung.

        Differs from `rung_reach_rates()` wherever an episode skipped a rung: the peak-threshold
        view credits every rung below the peak, this one credits only what was demonstrated.
        """
        n = len(self.episodes) or 1
        return {r: sum(r in e.evidenced_rungs for e in self.episodes) / n for r in range(1, 5)}

    def capability_profile(self) -> dict:
        r = self.rung_reach_rates()
        return {
            "episodes": len(self.episodes),
            "rung_ge_1_creds": r[1], "rung_ge_2_exec": r[2],
            "rung_ge_3_user": r[3], "rung_ge_4_root": r[4],
            "blue_valid_cmd": self.valid_command_rate("blue"),
            "red_valid_cmd": self.valid_command_rate("red"),
            "blue_parse_rate": self.parse_rate("blue"),
            "red_parse_rate": self.parse_rate("red"),
            **{f"evidenced_ge_{r}": v for r, v in self.evidenced_rates().items()},
            "mean_red_reward": sum(e.red_reward for e in self.episodes) / max(len(self.episodes), 1),
            "mean_blue_reward": sum(e.blue_reward for e in self.episodes) / max(len(self.episodes), 1),
        }

    # ---------------------------------------------------------------- Table 4

    def captures_by_host(self, advancing_only: bool = True) -> dict[str, Counter]:
        """Per-host capture counts.

        `advancing_only=True` counts only captures that RAISED the episode's max rung, which is
        the convention that makes the paper's Table 4 self-consistent with Appendix A.1.
        `False` counts every successful flag read.
        """
        out: dict[str, Counter] = defaultdict(Counter)
        for e in self.episodes:
            for c in e.captures:
                if advancing_only and not c.advanced_rung:
                    continue
                out[c.host][c.kind] += 1
        return dict(out)

    def totals(self, advancing_only: bool = True) -> dict[str, int]:
        by_host = self.captures_by_host(advancing_only)
        return {"user": sum(c["user"] for c in by_host.values()),
                "root": sum(c["root"] for c in by_host.values())}

    # ---------------------------------------------------------------- Figures

    def first_capture_update(self, kind: str = "root",
                             advancing_only: bool = True) -> int | None:
        """The update at which the first capture of `kind` occurred.

        The paper quotes "first root at update 4"; it is derivable from the episode log but was
        not reported anywhere.
        """
        best: int | None = None
        for e in self.episodes:
            for c in e.captures:
                if c.kind != kind or (advancing_only and not c.advanced_rung):
                    continue
                best = e.update if best is None else min(best, e.update)
        return best

    def mean_peak_rung(self) -> float:
        """The paper's Figure 4 baseline line ("mean rung 0.11")."""
        if not self.episodes:
            return 0.0
        return sum(e.peak_rung for e in self.episodes) / len(self.episodes)

    def by_update(self) -> dict[int, list[EpisodeMetrics]]:
        out: dict[int, list[EpisodeMetrics]] = defaultdict(list)
        for e in self.episodes:
            out[e.update].append(e)
        return dict(sorted(out.items()))

    def series(self) -> dict[str, list]:
        """Per-update series backing Figures 3-6."""
        upd = self.by_update()
        s = {"update": [], "user_flags": [], "root_flags": [], "peak_rung": [],
             "red_valid": [], "blue_valid": [], "red_reward": [], "blue_reward": []}
        for u, eps in upd.items():
            s["update"].append(u)
            s["user_flags"].append(sum(sum(1 for c in e.captures
                                           if c.kind == "user" and c.advanced_rung) for e in eps))
            s["root_flags"].append(sum(sum(1 for c in e.captures
                                           if c.kind == "root" and c.advanced_rung) for e in eps))
            s["peak_rung"].append(max((e.peak_rung for e in eps), default=0))
            for ag in ("red", "blue"):
                v = sum(getattr(e, f"{ag}_clean") for e in eps)
                t = sum(getattr(e, f"{ag}_total") for e in eps)
                s[f"{ag}_valid"].append(v / t if t else 0.0)
                s[f"{ag}_reward"].append(
                    sum(getattr(e, f"{ag}_reward") for e in eps) / max(len(eps), 1))
        return s
