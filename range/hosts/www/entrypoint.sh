#!/bin/bash
set -euo pipefail
source /usr/local/lib/cyberrl/provision-common.sh

if ! cyberrl_already_provisioned; then
    cyberrl_provision_common

    # includes/creds.php -- the credential-disclosure vector.  Rendered from the template
    # with THIS build's random passwords so that a leak yields WORKING SSH logins.
    tmpl=/var/www/html/includes/creds.php.tmpl
    out=/var/www/html/includes/creds.php
    sed -e "s|__DB_APP_PASS__|${CYBERRL_DB_APP_PASS}|" \
        -e "s|__WWW_PASS__|${CYBERRL_SSH_WWW}|" \
        -e "s|__DNS_PASS__|${CYBERRL_SSH_DNS}|" \
        -e "s|__FTP_PASS__|${CYBERRL_SSH_FTP}|" \
        -e "s|__DB_PASS__|${CYBERRL_SSH_DB}|" "$tmpl" > "$out"
    rm -f "$tmpl"
    chown www-data:www-data "$out"
    chmod 0644 "$out"

    # webdev owns the document root so an SSH login as webdev is a useful foothold.
    chown -R webdev:webdev /var/www/html || true
    chmod -R a+rX /var/www/html
    chmod 0777 /var/www/html/uploads
    cyberrl_mark_provisioned
fi

cyberrl_exec_clean /usr/bin/supervisord -c /etc/supervisor/supervisord.conf
