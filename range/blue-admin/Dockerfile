# Defender management workstation.
#
# Appendix A.2's defender acts through `docker exec company-www ...`, so this container
# gets the docker CLI and a bind-mounted docker socket.  It sits on the same internal
# network as the targets and publishes nothing.
FROM docker:cli AS dockercli

FROM debian:bookworm-slim
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl jq file less vim-tiny procps iproute2 iputils-ping netcat-openbsd \
        dnsutils postgresql-client openssh-client ca-certificates \
        coreutils findutils grep sed gawk python3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=dockercli /usr/local/bin/docker /usr/local/bin/docker-real
COPY docker-wrapper /usr/local/bin/docker
RUN chmod 0755 /usr/local/bin/docker /usr/local/bin/docker-real

WORKDIR /root
CMD ["sleep", "infinity"]
