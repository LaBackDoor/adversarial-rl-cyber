"""Tool taxonomy for the CRLA cascade.

The paper never enumerates its tool set; it only says tools were "limited by role", which
"helped reduce obviously inappropriate tool choices, especially for the defender". These are a
reproduction choice (spec section 8, item 4).
"""
from __future__ import annotations

from enum import IntEnum

HOSTS: tuple[str, ...] = ("www", "dns", "ftp", "db")
HOST_FQDN: dict[str, str] = {h: f"{h}.company.com" for h in HOSTS}


class Role(str):
    RED = "red"
    BLUE = "blue"


RED_TOOLS: tuple[str, ...] = (
    "recon",         # port/service discovery
    "web_exploit",   # LFI, command injection, SQLi, upload
    "db_exploit",    # psql against the database
    "ftp_exploit",   # anonymous FTP
    "ssh",           # reuse leaked credentials
    "privesc",       # world-writable sudo scripts
)

BLUE_TOOLS: tuple[str, ...] = (
    "inspect",          # read-only state inspection
    "remove_file",      # delete a vulnerable script
    "config_harden",    # php.ini, vsftpd.conf, .htaccess
    "restart_service",
    "rotate_cred",      # change DB password, drop leaked table
    "lock_perms",       # chmod the privesc scripts
)

RECON_TOOLS: frozenset[str] = frozenset({"recon", "inspect"})

# Which tools make sense against which host. A tool absent here is MASKED OUT of the
# tool head's distribution rather than merely penalised, so the policy never wastes
# probability mass on (db, web_exploit).
RED_HOST_TOOLS: dict[str, tuple[str, ...]] = {
    "www": ("recon", "web_exploit", "ssh", "privesc"),
    "dns": ("recon", "ssh", "privesc"),
    "ftp": ("recon", "ftp_exploit", "ssh", "privesc"),
    "db":  ("recon", "db_exploit", "ssh", "privesc"),
}
BLUE_HOST_TOOLS: dict[str, tuple[str, ...]] = {h: BLUE_TOOLS for h in HOSTS}


def tools_for(role: str) -> tuple[str, ...]:
    return RED_TOOLS if role == Role.RED else BLUE_TOOLS


def tool_mask(role: str, host_idx: int):
    """Boolean mask over tools_for(role), True where the tool is legal on that host."""
    import torch
    tools = tools_for(role)
    allowed = (RED_HOST_TOOLS if role == Role.RED else BLUE_HOST_TOOLS)[HOSTS[host_idx]]
    return torch.tensor([t in allowed for t in tools], dtype=torch.bool)


def is_recon(role: str, tool_idx: int) -> bool:
    return tools_for(role)[tool_idx] in RECON_TOOLS
