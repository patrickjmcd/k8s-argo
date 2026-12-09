#!/usr/bin/env bash
# One-off: creates vaults/Kubernetes/items/peppercorn-move-login for
# apps/peppercorn while it runs against move-server instead of Pepper's
# cloud. It copies the move-server login (vaults/Kubernetes/items/move-server)
# into fields named PEPPERCORN_EMAIL / PEPPERCORN_PASSWORD, which peppercorn
# loads after its own item so they win. Nothing is printed. The real
# Merkury login in vaults/Kubernetes/items/peppercorn is not touched.
set -euo pipefail

eval "$(op signin)"

EMAIL=$(op item get move-server --vault Kubernetes --fields MOVE_AUTH_EMAIL)
PW=$(op item get move-server --vault Kubernetes --fields MOVE_AUTH_PASSWORD --reveal)
op item create --vault Kubernetes --category login --title peppercorn-move-login \
  "PEPPERCORN_EMAIL[text]=$EMAIL" \
  "PEPPERCORN_PASSWORD[password]=$PW" >/dev/null
unset PW
echo "created: peppercorn-move-login"
