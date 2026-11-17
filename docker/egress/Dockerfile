FROM ubuntu:24.04
RUN apt-get update \
    && apt-get install -y --no-install-recommends nftables \
    && rm -rf /var/lib/apt/lists/*
COPY --chmod=0755 entrypoint.sh /opt/egress-sidecar/entrypoint.sh
COPY --chmod=0755 network-policy /usr/local/bin/network-policy
ENTRYPOINT ["/opt/egress-sidecar/entrypoint.sh"]
