#!/usr/bin/env bash
# One-off: creates vaults/Kubernetes/items/peppercorn for apps/peppercorn:
# the Merkury Smart (Pepper) account login peppercorn uses to call the camera.
set -euo pipefail

eval "$(op signin)"

ask() { local v; read -r -p "$1: " v; printf '%s' "$v"; }
asks() { local v; read -r -s -p "$1: " v; echo >&2; printf '%s' "$v"; }

EMAIL=$(ask "Merkury Smart account email")
PASSWORD=$(asks "Merkury Smart account password")

op item create --vault Kubernetes --category login --title peppercorn \
  "PEPPERCORN_EMAIL[text]=$EMAIL" \
  "PEPPERCORN_PASSWORD[password]=$PASSWORD" >/dev/null
echo "created: peppercorn"
