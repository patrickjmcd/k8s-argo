#!/usr/bin/env bash
# One-off: creates vaults/Kubernetes/items/admin-ui-basicauth, the login for
# the LAN admin UIs behind Traefik basic auth (Longhorn, Dozzle, Prometheus,
# Alertmanager, Traefik dashboard; see the admin-ui-basicauth Middlewares).
# The password is generated and piped straight into 1Password (never
# printed); field "users" holds the htpasswd line Traefik reads.
set -euo pipefail

USERNAME=${1:-patrickjmcd}
eval "$(op signin)"

PASSWORD=$(openssl rand -base64 30 | tr -d '/+=' | cut -c1-32)
HASH=$(printf '%s' "$PASSWORD" | openssl passwd -apr1 -stdin)

op item create --vault Kubernetes --category login --title admin-ui-basicauth \
  --url https://longhorn.x.pmcd.io \
  "username=$USERNAME" "password=$PASSWORD" \
  "users[password]=$USERNAME:$HASH" >/dev/null
echo "created: admin-ui-basicauth (user $USERNAME)"
