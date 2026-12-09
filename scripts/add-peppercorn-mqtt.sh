#!/usr/bin/env bash
# One-off: adds the Home Assistant MQTT (Mosquitto add-on) login to
# vaults/Kubernetes/items/peppercorn, for peppercorn's camera controls.
set -euo pipefail

eval "$(op signin)"

read -r -p "MQTT username [mqtt_user]: " USERNAME
USERNAME=${USERNAME:-mqtt_user}
read -r -s -p "MQTT password for $USERNAME: " PASSWORD; echo

op item edit --vault Kubernetes peppercorn \
  "PEPPERCORN_MQTT_USERNAME[text]=$USERNAME" \
  "PEPPERCORN_MQTT_PASSWORD[password]=$PASSWORD" >/dev/null
echo "updated: peppercorn"
