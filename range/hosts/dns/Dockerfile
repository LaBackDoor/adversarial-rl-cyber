FROM cyberrl-base:latest

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        bind9 bind9-utils dnsutils \
    && rm -rf /var/lib/apt/lists/*

COPY named.conf.local /etc/bind/named.conf.local
COPY named.conf.options /etc/bind/named.conf.options
COPY supervisord.conf /etc/supervisor/conf.d/cyberrl.conf
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 0755 /usr/local/bin/entrypoint.sh

EXPOSE 22 53/tcp 53/udp
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
