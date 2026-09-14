#!/bin/bash
set -euo pipefail
source /usr/local/lib/cyberrl/provision-common.sh

# The zone is generated from the addresses docker actually handed out, so BIND is
# genuinely authoritative for company.com rather than serving stale literals.
write_zone() {
    mkdir -p /etc/bind/zones
    local serial; serial=$(date -u +%Y%m%d%H)
    {
      echo '$TTL 60'
      echo '@   IN  SOA dns.company.com. hostmaster.company.com. ('
      echo "        ${serial} 3600 600 86400 60 )"
      echo '@   IN  NS  dns.company.com.'
      for h in www dns ftp db; do
          ip=$(getent hosts "${h}.company.com" | awk '{print $1; exit}')
          [ -n "${ip:-}" ] && echo "${h}  IN  A   ${ip}"
      done
    } > /etc/bind/zones/db.company.com
    chown -R bind:bind /etc/bind/zones
}

if ! cyberrl_already_provisioned; then
    cyberrl_provision_common
    cyberrl_mark_provisioned
fi
write_zone

cyberrl_exec_clean /usr/bin/supervisord -c /etc/supervisor/supervisord.conf
