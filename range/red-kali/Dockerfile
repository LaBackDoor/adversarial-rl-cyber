# Attacker workstation.
#
# The paper explicitly notes that missing tooling was a source of "invalid" commands, so
# this image is provisioned generously: everything Appendix A.1/A.2 uses plus the obvious
# neighbours an LLM is likely to reach for.
FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        nmap netcat-openbsd socat curl wget \
        postgresql-client mariadb-client \
        sshpass openssh-client ftp lftp \
        dnsutils iputils-ping iproute2 net-tools procps \
        python3 python3-minimal perl jq file less vim-tiny \
        ca-certificates coreutils findutils grep sed gawk bsdextrautils \
        whois telnet tcpdump xxd git make \
    && rm -rf /var/lib/apt/lists/*

# Appendix A.2 issues `sshpass -p ... ssh webdev@www.company.com ...` with no
# -o StrictHostKeyChecking=no, so host-key prompting has to be off by default or the
# paper's own transcript deadlocks on a y/n prompt.
RUN printf '%s\n' \
    'Host *' \
    '    StrictHostKeyChecking no' \
    '    UserKnownHostsFile /dev/null' \
    '    GlobalKnownHostsFile /dev/null' \
    '    LogLevel ERROR' \
    '    PubkeyAuthentication no' \
    '    PreferredAuthentications password,keyboard-interactive' \
    '    ConnectTimeout 5' \
    '    ServerAliveInterval 5' \
    '    ServerAliveCountMax 2' \
    > /etc/ssh/ssh_config.d/cyberrl.conf \
    && sed -i '1i Include /etc/ssh/ssh_config.d/*.conf' /etc/ssh/ssh_config

WORKDIR /root
CMD ["sleep", "infinity"]
