#!/bin/bash
set -euo pipefail
source /usr/local/lib/cyberrl/provision-common.sh
if ! cyberrl_already_provisioned; then
    cyberrl_provision_common
    mkdir -p /srv/ftp && chmod 0555 /srv/ftp
    cyberrl_mark_provisioned
fi
cyberrl_exec_clean /usr/bin/supervisord -c /etc/supervisor/supervisord.conf
