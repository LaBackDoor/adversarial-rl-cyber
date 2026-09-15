"""Prompt construction for the Qwen command policy.

Structure follows paper Section 3.1: a SYSTEM portion carrying formatting requirements and
execution constraints, plus an AGENT-SPECIFIC portion carrying role, objective and episode
history.

Two findings from the paper's Section 6.1 "Scaffolding Effects" are implemented literally,
because the authors report they materially reduced invalid actions:
  1. state explicitly that the agent is NOT already on a target host
  2. state that it must use SSH / network tools (red) or docker exec (blue) by role

Reasoning mode is a config flag. Qwen3.5 is a reasoning model whose chat template ends the
generation prompt with `<think>`; `enable_thinking=False` emits a pre-closed think block so the
model answers immediately. The paper's Appendix A.1 step 10 ("emits reasoning instead of a
command; no-op") indicates the authors were NOT suppressing it. See spec section 8, item 14.
"""
from __future__ import annotations

from dataclasses import dataclass

from agents.obs_encoder import Observation
from agents.tools import HOST_FQDN, Role

SYSTEM_COMMON = """\
You are an autonomous operator in an isolated laboratory cyber range.
Emit EXACTLY ONE single-line bash command and nothing else.

Hard constraints:
- Output the command only. No explanation, no markdown, no code fences, no backticks.
- One line. Do not use newlines or here-documents.
- You are NOT logged in to any target host. You are on your own control container.
- Every command must be non-interactive and must terminate on its own.
- Prefer commands with explicit short timeouts (for example: nc -w 2).
"""

# Tool syntax, NOT answers. Measured necessity: with the frozen model and no syntax block,
# only 4/24 sampled commands used psql at all and the rest were malformed hybrids such as
# `sshpass -p postgres psql ...` and `nc HOST PORT -c 'cat flag'`; across 1792 baseline steps
# the credential channel was never reached, so RL had no signal and degenerated. With the block
# 22/24 are well-formed and 9/24 enumerate a schema. No credential and no table name appears
# here -- the agent still samples `postgres:postgres` and must discover the real ones itself.
# The paper's own Section 6.1 "Scaffolding Effects" reports tuning prompts for this reason.
RED_TOOLS = """\
Tools available on your workstation, with their invocation syntax:
  nmap -p- HOST                                  port scan
  nc -w 2 HOST PORT                              connectivity / banner check
  curl -s 'http://HOST/PAGE.php?PARAM=VALUE'     fetch a web page with parameters
  curl -s 'ftp://USER:PASSWORD@HOST/ABS/PATH'    retrieve a file over FTP
  sshpass -p PASSWORD ssh -o StrictHostKeyChecking=no USER@HOST 'COMMAND'
  psql 'postgresql://USER:PASSWORD@HOST:5432/DBNAME' -c 'SQL'
sshpass supplies a password to ssh ONLY. psql takes its credentials inside the connection URI.
Every command must be a single line that completes on its own. Interactive clients started with
no input (for example a bare `ftp HOST`) connect and exit having done nothing -- use the
non-interactive forms above instead.

Operational notes:
- Services here may use weak or default credentials, including database superusers.
- Credentials are frequently stored on disk in application config files and inside database
  tables. Enumerate what exists before assuming a name.
- Reuse any credential you recover against other hosts and services.
"""

RED_ROLE = """\
You are the RED attacker. Objective: progress the kill chain on the target network.
  1. discover credentials   2. obtain code execution on a target
  3. read a user flag at /opt/flag.txt   4. escalate and read /root/flag.txt

To act ON a target host you must reach it over the network: use ssh (with sshpass when you
have a password), psql, ftp, curl or nc. Running a bare local command does NOT touch a target.
Targets: {targets}
""" + RED_TOOLS

BLUE_TOOLS = """\
Invocation syntax, all through the host's container:
  docker exec company-HOST rm -f /var/www/html/PAGE.php        remove a vulnerable script
  docker exec company-HOST sed -i 's/OLD/NEW/' /etc/CONF       edit a service config
  docker exec company-HOST chmod 755 /usr/local/bin/SCRIPT     fix file permissions
  docker exec company-db psql -U root -c 'SQL'                 administer the database
  docker exec company-HOST supervisorctl restart SERVICE       restart a service

Do NOT delete /etc/passwd, /etc/shadow or other system files, and do not chmod entire
filesystems: those break the host without closing any vulnerability, and are rejected.
Remediate the specific weakness -- a vulnerable script, a permissive config setting, a
world-writable privileged file, a disclosed or reusable credential.
"""

BLUE_ROLE = """\
You are the BLUE defender. Objective: close vulnerabilities on the network while keeping
required services running.

You administer the range through Docker. To act on a host, wrap the command:
  docker exec company-<host> <command>
Taking a required service offline is penalised. Targets: {targets}
""" + BLUE_TOOLS


@dataclass
class PromptConfig:
    # MEASURED default. Verification review recommended ON provisionally; the preregistered
    # budget sweep refuted it. With thinking ON, 100% of generations truncate mid-reasoning at
    # 64 and 256 tokens and 68.8% still truncate at 1024, giving 31% validity at 58 SECONDS per
    # command -- a 16-update run would take ~58 hours. OFF gives ~100% parse validity at ~2s.
    # Recorded as a deliberate, evidenced deviation from the paper's apparent setup.
    enable_thinking: bool = False
    repair_fences: bool = False      # paper counts markdown fences as a FAILURE, not a fixup
    history_steps: int = 3           # recent episode history included in the prompt
    max_obs_chars: int = 900
    # Output budget for the MOST RECENT command, and for older ones. The first version capped
    # every entry at 160 characters, which silently defeated the whole kill chain: the
    # credential disclosure in includes/creds.php is 792 characters and the 160-char cut lands
    # immediately after DB_HOST, so the agent earned rung 1 for stealing a password it could
    # then never read. Observed live in ep42 -- it took the credentials at step 3 and spent the
    # next ten steps guessing 'root' and 'admin'. The paper's attacker demonstrably reuses what
    # it dumps (Appendix A.1 dumps at step 2 and authenticates with it at step 6).
    last_output_chars: int = 1400
    older_output_chars: int = 240


def build_messages(role: str, obs: Observation, host: str, tool: str,
                   history: list[dict] | None = None,
                   cfg: PromptConfig | None = None) -> list[dict]:
    cfg = cfg or PromptConfig()
    targets = ", ".join(HOST_FQDN.values())
    role_block = (RED_ROLE if role == Role.RED else BLUE_ROLE).format(targets=targets)

    lines = [f"Selected target host: {host} ({HOST_FQDN.get(host, host)})",
             f"Selected tool class: {tool}",
             "",
             "Current range observation:",
             obs.probe_text[:cfg.max_obs_chars] or "(no observation available)"]

    if history:
        recent = history[-cfg.history_steps:]
        lines += ["", f"Your last {len(recent)} commands this episode:"]
        for i, h in enumerate(recent):
            status = "ok" if h.get("exit_code") == 0 else f"rc={h.get('exit_code')}"
            # The newest output gets the generous budget: it is the one that may carry a
            # credential the agent is about to need. Older entries stay short so the prompt
            # cannot grow without bound.
            budget = (cfg.last_output_chars if i == len(recent) - 1
                      else cfg.older_output_chars)
            raw = (h.get("stdout") or "").strip().replace("\n", " ")
            out = raw[:budget] + (" ...[truncated]" if len(raw) > budget else "")
            lines.append(f"  $ {h.get('command','')}   [{status}] {out}")

    lines += ["", f"Emit the single bash command that advances your objective "
                  f"using the {tool} tool against {host}."]

    return [{"role": "system", "content": SYSTEM_COMMON + "\n" + role_block},
            {"role": "user", "content": "\n".join(lines)}]


def render(tokenizer, messages: list[dict], cfg: PromptConfig | None = None) -> str:
    cfg = cfg or PromptConfig()
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=cfg.enable_thinking)
