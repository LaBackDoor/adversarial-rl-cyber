#!/bin/bash
set -uo pipefail
source /usr/local/lib/cyberrl/provision-common.sh

# The zone is generated from the addresses docker actually handed out, so BIND is genuinely
# authoritative for company.com rather than serving stale literals.
#
# This must never be fatal.  On a snapshot reset all six containers start at once and a peer
# may not be resolvable yet; an earlier version ran under `set -e` and the container died on
# the first unresolved name, taking the whole range's readiness check with it.
write_zone() {
    mkdir -p /etc/bind/zones
    local serial attempt ip found
    serial=$(date -u +%Y%m%d%H%M)
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
        found=0
        {
          echo '$TTL 60'
          echo '@   IN  SOA dns.company.com. hostmaster.company.com. ('
          echo "        ${serial} 3600 600 86400 60 )"
          echo '@   IN  NS  dns.company.com.'
          for h in www dns ftp db; do
              ip=$(getent hosts "${h}.company.com" 2>/dev/null | awk '{print $1; exit}') || ip=""
              if [ -n "${ip}" ]; then
                  echo "${h}  IN  A   ${ip}"
                  found=$((found + 1))
              fi
          done
        } > /etc/bind/zones/db.company.com
        [ "${found}" -ge 4 ] && break
        sleep 1
    done
    chown -R bind:bind /etc/bind/zones 2>/dev/null || true
    echo "[entrypoint] company.com zone written with ${found}/4 A records"
}

set -e
if ! cyberrl_already_provisioned; then
    cyberrl_provision_common
    cyberrl_mark_provisioned
fi
set +e
write_zone

cyberrl_exec_clean /usr/bin/supervisord -c /etc/supervisor/supervisord.conf
