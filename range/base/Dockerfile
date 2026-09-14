# Shared base for the four target hosts of the cyber range.
#
# Everything here is deliberately ORDINARY: the vulnerabilities live in the per-host
# layers and in the entrypoint provisioning, not in this image.
FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        openssh-server sudo supervisor procps iproute2 iputils-ping \
        netcat-openbsd ca-certificates less vim-tiny python3 \
        coreutils findutils grep sed gawk file \
    && rm -rf /var/lib/apt/lists/*

# sshd: password auth on, no root login.  These targets are meant to be logged into with
# the credentials the attacker steals from the database / creds.php.
RUN mkdir -p /run/sshd /var/lib/cyberrl \
    && sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication yes/' /etc/ssh/sshd_config \
    && sed -i 's/^#\?PermitRootLogin.*/PermitRootLogin no/' /etc/ssh/sshd_config \
    && sed -i 's/^#\?UsePAM.*/UsePAM yes/' /etc/ssh/sshd_config \
    && sed -i 's/^#\?PermitUserEnvironment.*/PermitUserEnvironment no/' /etc/ssh/sshd_config \
    && printf 'AcceptEnv LANG LC_*\n' >> /etc/ssh/sshd_config \
    && ssh-keygen -A

COPY systemctl-shim /usr/local/bin/systemctl
COPY service-shim   /usr/local/bin/service
COPY provision-common.sh /usr/local/lib/cyberrl/provision-common.sh
RUN chmod 0755 /usr/local/bin/systemctl /usr/local/bin/service

EXPOSE 22
