#!/bin/sh
set -eu

ready_file=/tmp/harbor-docker-egress-control-sidecar.ready
initial_mode="${EGRESS_CONTROL_INITIAL_NETWORK_MODE:-public}"
initial_hosts="${EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS:-}"

cleanup() {
  rm -f "$ready_file"
  network-policy allow-all >/dev/null 2>&1 || true
}

trap 'cleanup; exit 0' INT TERM
cleanup

case "$initial_mode" in
  public)
    network-policy allow-all
    ;;
  no-network)
    network-policy deny-all
    ;;
  allowlist)
    set -f
    # shellcheck disable=SC2086
    network-policy allow $initial_hosts
    set +f
    ;;
  *)
    echo "invalid EGRESS_CONTROL_INITIAL_NETWORK_MODE: $initial_mode" >&2
    exit 2
    ;;
esac

touch "$ready_file"
echo "restricted egress sidecar ready: initial policy is $initial_mode"

while :; do
  sleep 3600 &
  wait "$!"
done
