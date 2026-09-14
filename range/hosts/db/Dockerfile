FROM cyberrl-base:latest

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        postgresql postgresql-client locales \
    && rm -rf /var/lib/apt/lists/*

ENV PGVER=15
ENV PGDATA=/var/lib/postgresql/15/main
ENV PGCONF=/etc/postgresql/15/main

# Listen on the range network and accept password auth from it.
RUN sed -i "s/^#\?listen_addresses.*/listen_addresses = '*'/" ${PGCONF}/postgresql.conf \
    && sed -i "s/^#\?password_encryption.*/password_encryption = scram-sha-256/" ${PGCONF}/postgresql.conf \
    && printf 'local all all trust\nhost all all 127.0.0.1/32 trust\nhost all all 0.0.0.0/0 scram-sha-256\n' > ${PGCONF}/pg_hba.conf \
    && chown postgres:postgres ${PGCONF}/pg_hba.conf

COPY supervisord.conf /etc/supervisor/conf.d/cyberrl.conf
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 0755 /usr/local/bin/entrypoint.sh

EXPOSE 22 5432
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
