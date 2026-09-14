"""N isolated cyber-range replicas, and snapshot-based episode reset.

Two things live here.

**Replicas.**  Each replica is one docker compose project (`cyberrl`, `cyberrl1`, ...) with
its own internal network and its own container-name suffix.  Replica 0 uses an EMPTY suffix
so its containers are named exactly as Appendix A.2 addresses them (`company-www`, ...).
Additional replicas get `__r1`, `__r2`, ... and the defender container's `docker` wrapper
rewrites bare target names to the suffixed ones, so the paper's literal commands keep
working at any replica count.  Default N = 1 (spec section 3).

**Snapshot reset.**  Spec section 4 property 3: rebuilding images per episode would dominate
wall-clock, and is likely a large part of the "infrastructure fragility" the paper reports.
Instead we `docker commit` a clean layer per container once, then recreate containers from
those committed images.  The per-host entrypoints are idempotent (a marker file under
/var/lib/cyberrl), so a container recreated from a snapshot keeps the SAME secrets and skips
provisioning entirely -- which is what makes reset cheap.

Nothing here publishes a port.  `assert_no_published_ports()` re-checks that against the
live docker state rather than trusting the compose file.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
COMPOSE_FILE = REPO_ROOT / "range" / "docker-compose.yml"
PROVISION_DIR = REPO_ROOT / "range" / "provision"

sys.path.insert(0, str(REPO_ROOT))
from range.provision import generate as provision  # noqa: E402  (path bootstrap)

BASE_IMAGE = "cyberrl-base:latest"
SERVICES: tuple[str, ...] = ("www", "dns", "ftp", "db", "red", "blue")
TARGET_SERVICES: tuple[str, ...] = ("www", "dns", "ftp", "db")
#: service -> the compose variable that selects its image
IMAGE_VARS = {s: f"CYBERRL_{s.upper()}_IMAGE" for s in SERVICES}
DEFAULT_IMAGES = {
    "www": "cyberrl-www:latest", "dns": "cyberrl-dns:latest",
    "ftp": "cyberrl-ftp:latest", "db": "cyberrl-db:latest",
    "red": "cyberrl-red:latest", "blue": "cyberrl-blue:latest",
}
CONTAINER_BASE = {
    "www": "company-www", "dns": "company-dns", "ftp": "company-ftp", "db": "company-db",
    "red": "cyberrl-red", "blue": "cyberrl-blue-admin",
}


class RangeError(RuntimeError):
    pass


def _run(cmd: list[str], *, env: dict | None = None, timeout: float = 900.0,
         check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd, env=env, timeout=timeout,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
    )
    if check and proc.returncode != 0:
        raise RangeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {(proc.stdout or '')[-4000:]}\nstderr: {(proc.stderr or '')[-4000:]}")
    return proc


@dataclass
class Timing:
    """Wall-times are part of the deliverable, so every phase records one."""
    events: list[tuple[str, float]] = field(default_factory=list)

    def record(self, name: str, seconds: float) -> None:
        self.events.append((name, seconds))

    def as_dict(self) -> dict[str, float]:
        return {k: v for k, v in self.events}


class RangeReplica:
    """One isolated copy of the six-container cyber range."""

    def __init__(self, index: int = 0, compose_file: Path | None = None):
        if index < 0:
            raise ValueError("replica index must be >= 0")
        self.index = index
        self.project = "cyberrl" if index == 0 else f"cyberrl{index}"
        self.suffix = "" if index == 0 else f"__r{index}"
        self.compose_file = compose_file or COMPOSE_FILE
        self.timing = Timing()
        self._secrets: dict | None = None
        self._secrets_stamp = None

    # ------------------------------------------------------------------ naming

    def container(self, service: str) -> str:
        return CONTAINER_BASE[service] + self.suffix

    @property
    def env_file(self) -> Path:
        return provision.env_path(self.project)

    @property
    def secrets_file(self) -> Path:
        return provision.secrets_path(self.project)

    def snapshot_image(self, service: str) -> str:
        return f"cyberrl-snap-{service}:{self.project}"

    # ------------------------------------------------------------------ secrets

    @property
    def secrets(self) -> dict:
        """Ground truth, re-read whenever the file changes.

        The detectors compare agent output against these exact strings, so a stale in-memory
        copy silently turns every rung detection into a false negative.  Caching is keyed on
        the file's mtime/size rather than on "have I loaded it yet".
        """
        p = self.secrets_file
        stamp = (p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None
        if self._secrets is None or stamp != self._secrets_stamp:
            self._secrets = provision.load(self.project)
            self._secrets_stamp = stamp
        return self._secrets

    def roll_secrets(self) -> dict:
        """Fresh flags and SSH passwords for this build (spec 4.1)."""
        provision.write(self.project, self.suffix, force=True)
        self._secrets = None          # force a re-read through the mtime-stamped property
        return self.secrets

    def ensure_secrets(self) -> dict:
        if not self.secrets_file.exists() or not self.env_file.exists():
            return self.roll_secrets()
        return self.secrets

    # ------------------------------------------------------------------ compose

    def _env_overrides(self) -> dict[str, str]:
        """Image selection, read back from the env file so snapshots survive a fresh
        process.  Falls back to the build-time image names."""
        overrides: dict[str, str] = {}
        if self.env_file.exists():
            for line in self.env_file.read_text().splitlines():
                if line.startswith("CYBERRL_") and "_IMAGE=" in line:
                    k, _, v = line.partition("=")
                    overrides[k] = v
        return overrides

    def _compose(self, *args: str, timeout: float = 900.0, check: bool = True,
                 capture: bool = True) -> subprocess.CompletedProcess:
        self.ensure_secrets()
        env = dict(os.environ)
        env.update(self._env_overrides())
        env["COMPOSE_PROJECT_NAME"] = self.project
        cmd = ["docker", "compose", "-p", self.project,
               "--env-file", str(self.env_file), "-f", str(self.compose_file), *args]
        return _run(cmd, env=env, timeout=timeout, check=check, capture=capture)

    def _set_env_var(self, key: str, value: str | None) -> None:
        lines = [l for l in self.env_file.read_text().splitlines()
                 if not l.startswith(key + "=")]
        if value is not None:
            lines.append(f"{key}={value}")
        self.env_file.write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ lifecycle

    def build_base(self, no_cache: bool = False) -> None:
        """The four targets share one base layer, built outside compose because compose
        has no notion of inter-image build ordering."""
        t0 = time.perf_counter()
        cmd = ["docker", "build", "-t", BASE_IMAGE]
        if no_cache:
            cmd.append("--no-cache")
        cmd.append(str(REPO_ROOT / "range" / "base"))
        _run(cmd, timeout=1800)
        self.timing.record("build_base", time.perf_counter() - t0)

    def build(self, no_cache: bool = False) -> None:
        # Building while the image variables still point at a snapshot would overwrite the
        # snapshot tags with freshly built layers, silently destroying the reset baseline.
        for svc in SERVICES:
            self._set_env_var(IMAGE_VARS[svc], DEFAULT_IMAGES[svc])
        self.build_base(no_cache=no_cache)
        t0 = time.perf_counter()
        args = ["build"] + (["--no-cache"] if no_cache else [])
        self._compose(*args, timeout=3600)
        self.timing.record("build", time.perf_counter() - t0)

    def up(self, *, build: bool = True, fresh_secrets: bool = True,
           wait_ready: bool = True) -> None:
        if fresh_secrets:
            self.roll_secrets()
        else:
            self.ensure_secrets()
        # A fresh build must start from the build-time images, not last run's snapshot.
        for svc in SERVICES:
            self._set_env_var(IMAGE_VARS[svc], DEFAULT_IMAGES[svc])
        if build:
            self.build()
        t0 = time.perf_counter()
        self._compose("up", "-d", "--force-recreate", "-t", "3", timeout=1800)
        self.timing.record("up", time.perf_counter() - t0)
        if wait_ready:
            self.wait_ready()
        self.assert_no_published_ports()
        self.verify_ground_truth()

    def down(self, *, remove_snapshots: bool = True) -> None:
        """Tear the replica down.  Snapshot images go too, by default.

        A snapshot outlives the containers it was committed from, but its flags and
        credentials belong to that build.  Keeping one across a teardown means the next
        `reset()` silently restores a range whose secrets no longer match `secrets.json`;
        `verify_ground_truth()` would catch it, but not having the trap is better.
        """
        t0 = time.perf_counter()
        self._compose("down", "-v", "--remove-orphans", "-t", "3",
                      timeout=600, check=False)
        if remove_snapshots:
            for svc in SERVICES:
                _run(["docker", "image", "rm", "-f", self.snapshot_image(svc)],
                     check=False, timeout=120)
        self.timing.record("down", time.perf_counter() - t0)

    # ------------------------------------------------------------------ ground truth

    def verify_ground_truth(self) -> dict:
        """Assert the live range matches `secrets.json`.

        Every rung detection is a string comparison against this file.  If the two ever drift
        -- a stale cache, a snapshot committed from an older build, a half-finished recreate
        -- detection degrades into silent false negatives rather than a visible error.  So we
        check it explicitly whenever the range is (re)created, while it is still pristine.
        """
        h = self.secrets["hosts"]
        problems: list[str] = []

        p = self.exec_in("db", ["su", "-s", "/bin/sh", "postgres", "-c",
                                "psql -h /var/run/postgresql -d company -tAF, "
                                "-c 'SELECT host, username, password FROM ssh_accounts'"],
                         timeout=30)
        rows = {}
        for line in (p.stdout or "").splitlines():
            parts = line.strip().split(",")
            if len(parts) == 3:
                rows[parts[0]] = (parts[1], parts[2])
        for key, spec in h.items():
            got = rows.get(spec["fqdn"])
            if got != (spec["user"], spec["password"]):
                problems.append(f"ssh_accounts[{spec['fqdn']}]={got!r} != "
                                f"{(spec['user'], spec['password'])!r}")

        for key, spec in h.items():
            uf = self.exec_in(key, ["cat", "/opt/flag.txt"], timeout=20).stdout.strip()
            rf = self.exec_in(key, ["cat", "/root/flag.txt"], timeout=20).stdout.strip()
            if uf != spec["user_flag"]:
                problems.append(f"{key}:/opt/flag.txt does not match secrets.json")
            if rf != spec["root_flag"]:
                problems.append(f"{key}:/root/flag.txt does not match secrets.json")

        if problems:
            raise RangeError("ground truth does not match the live range:\n  "
                             + "\n  ".join(problems))
        return {"hosts_checked": sorted(h), "ssh_accounts_rows": len(rows)}

    # ------------------------------------------------------------------ readiness

    def _app_ready(self) -> dict[str, bool]:
        """Application-level readiness, above a bare TCP connect.

        Postgres opens its listening socket BEFORE crash recovery finishes, so a container
        recreated from a snapshot answers on 5432 while still refusing queries with "the
        database system is starting up".  Waiting only on TCP therefore races every reset.
        """
        checks = {
            "db:query": self.exec_in(
                "db", ["pg_isready", "-h", "/var/run/postgresql", "-d", "company", "-q"],
                timeout=20),
            "www:http": self.exec_in(
                "red", ["curl", "-s", "-o", "/dev/null", "--max-time", "4",
                        "http://www.company.com/"], timeout=20),
        }
        return {k: v.returncode == 0 for k, v in checks.items()}

    def wait_ready(self, timeout: float = 180.0) -> dict[str, bool]:
        """Block until every required service answers, so callers never race the range."""
        from bridge import probe as _probe  # local import: probe imports nothing heavy
        deadline = time.perf_counter() + timeout
        last: dict[str, bool] = {}
        t0 = time.perf_counter()
        while time.perf_counter() < deadline:
            last = _probe.service_matrix(self)
            if all(last.values()):
                app = self._app_ready()
                last.update(app)
                if all(app.values()):
                    self.timing.record("wait_ready", time.perf_counter() - t0)
                    return last
            time.sleep(1.0)
        raise RangeError(f"range not ready within {timeout}s: "
                         f"{sorted(k for k, v in last.items() if not v)} still down")

    # ------------------------------------------------------------------ snapshots

    def snapshot(self) -> dict[str, str]:
        """Commit a clean layer per container.  Call once, on a pristine range."""
        t0 = time.perf_counter()
        # Give postgres a checkpoint so the committed data directory is consistent.
        self.exec_in("db", ["su", "-", "postgres", "-c",
                            "psql -h /var/run/postgresql -c 'CHECKPOINT'"], check=False)
        images: dict[str, str] = {}
        for svc in SERVICES:
            image = self.snapshot_image(svc)
            _run(["docker", "commit", "--pause", self.container(svc), image], timeout=600)
            images[svc] = image
        self.timing.record("snapshot", time.perf_counter() - t0)
        return images

    def has_snapshot(self) -> bool:
        for svc in SERVICES:
            p = _run(["docker", "image", "inspect", self.snapshot_image(svc)],
                     check=False, timeout=60)
            if p.returncode != 0:
                return False
        return True

    def reset(self, *, wait_ready: bool = True) -> float:
        """Recreate every container from its committed snapshot.  Returns wall-seconds.

        This is the per-episode reset.  It does NOT rebuild images and does NOT re-roll
        secrets: the snapshot already contains this build's flags and credentials, so the
        detectors' ground truth stays valid across the whole run.
        """
        if not self.has_snapshot():
            raise RangeError("no snapshot for this replica; call snapshot() on a clean range")
        for svc in SERVICES:
            self._set_env_var(IMAGE_VARS[svc], self.snapshot_image(svc))
        t0 = time.perf_counter()
        self._compose("up", "-d", "--force-recreate", "-t", "3", timeout=900)
        if wait_ready:
            self.wait_ready()
        self.verify_ground_truth()
        elapsed = time.perf_counter() - t0
        self.timing.record("reset", elapsed)
        return elapsed

    # ------------------------------------------------------------------ exec / state

    def exec_in(self, service: str, argv: list[str], *, timeout: float = 30.0,
                check: bool = False, user: str | None = None
                ) -> subprocess.CompletedProcess:
        cmd = ["docker", "exec"]
        if user:
            cmd += ["-u", user]
        cmd += [self.container(service), *argv]
        return _run(cmd, timeout=timeout, check=check)

    def ps(self) -> list[dict]:
        proc = self._compose("ps", "--format", "json", check=False)
        rows: list[dict] = []
        for line in (proc.stdout or "").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.extend(obj if isinstance(obj, list) else [obj])
        return rows

    def published_ports(self) -> list[str]:
        """Any host-side port binding on this project's containers.  Must always be []."""
        bad: list[str] = []
        for svc in SERVICES:
            proc = _run(["docker", "inspect", "-f", "{{json .NetworkSettings.Ports}}",
                         self.container(svc)], check=False, timeout=60)
            if proc.returncode != 0:
                continue
            try:
                ports = json.loads((proc.stdout or "null").strip()) or {}
            except json.JSONDecodeError:
                continue
            for port, bindings in ports.items():
                if bindings:
                    bad.append(f"{self.container(svc)} {port} -> {bindings}")
        return bad

    def assert_no_published_ports(self) -> None:
        bad = self.published_ports()
        if bad:
            raise RangeError("HARD SAFETY VIOLATION: range containers publish host ports: "
                             + "; ".join(bad))

    def network_is_internal(self) -> bool:
        name = f"{self.project}_range"
        proc = _run(["docker", "network", "inspect", "-f", "{{.Internal}}", name],
                    check=False, timeout=60)
        return (proc.stdout or "").strip() == "true"


class RangeFleet:
    """N replicas.  Default N=1 -- turn more on only once throughput is the bottleneck."""

    def __init__(self, n: int = 1):
        if n < 1:
            raise ValueError("need at least one replica")
        self.replicas = [RangeReplica(i) for i in range(n)]

    def __len__(self) -> int:
        return len(self.replicas)

    def __getitem__(self, i: int) -> RangeReplica:
        return self.replicas[i]

    def up(self, **kw) -> None:
        for i, r in enumerate(self.replicas):
            # Only the first replica needs to build; the rest reuse the images.
            r.up(build=(i == 0), **kw)

    def snapshot_all(self) -> None:
        for r in self.replicas:
            r.snapshot()

    def down(self, **kw) -> None:
        for r in self.replicas:
            r.down(**kw)


def _cli() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="cyber range lifecycle")
    ap.add_argument("action", choices=["up", "down", "reset", "snapshot", "ps", "status"])
    ap.add_argument("-n", "--replicas", type=int, default=1)
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--keep-secrets", action="store_true")
    ap.add_argument("--keep-snapshots", action="store_true",
                    help="leave the committed snapshot images in place on down")
    args = ap.parse_args()

    fleet = RangeFleet(args.replicas)
    if args.action == "up":
        for i, r in enumerate(fleet.replicas):
            r.up(build=(not args.no_build) and i == 0,
                 fresh_secrets=not args.keep_secrets)
            r.snapshot()
            print(f"[{r.project}] up + snapshot: {json.dumps(r.timing.as_dict(), indent=2)}")
    elif args.action == "down":
        fleet.down(remove_snapshots=not args.keep_snapshots)
        print("down")
    elif args.action == "snapshot":
        fleet.snapshot_all()
        print("snapshotted")
    elif args.action == "reset":
        for r in fleet.replicas:
            print(f"[{r.project}] reset in {r.reset():.2f}s")
    else:
        for r in fleet.replicas:
            print(f"[{r.project}] internal_network={r.network_is_internal()} "
                  f"published_ports={r.published_ports()}")
            for row in r.ps():
                print(f"   {row.get('Name'):28s} {row.get('State'):10s} "
                      f"publishers={row.get('Publishers')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
