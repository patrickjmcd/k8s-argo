#!/bin/sh
# Push the cert-manager certificate (Secret unifi-cert-tls, mounted at /cert)
# to the UDM Pro and restart unifi-core, only when it differs from what the
# UDM already serves. UniFi OS has no certificate API: nginx serves 443 from
# /data/unifi-core/config/unifi-core.{crt,key}. See unifi-cert.cronjob.yaml.
set -eu

apk add --no-cache openssh-client openssl >/dev/null

DIR=/data/unifi-core/config
KEY=/tmp/id_ed25519
# The 1Password field holds the private key base64-encoded (single line),
# since multi-line values don't survive a 1Password text field reliably.
base64 -d /ssh/id_ed25519_b64 > "$KEY"
chmod 600 "$KEY"

udm() {
  ssh -i "$KEY" -o BatchMode=yes -o StrictHostKeyChecking=yes \
    -o UserKnownHostsFile=/etc/unifi-cert/known_hosts \
    -o ConnectTimeout=15 "root@$UDM_HOST" "$@"
}

want=$(cat /cert/tls.crt /cert/tls.key | sha256sum | cut -d' ' -f1)
have=$(udm "cat $DIR/unifi-core.crt $DIR/unifi-core.key | sha256sum" | cut -d' ' -f1)
if [ "$want" = "$have" ]; then
  echo "UDM already has the current certificate"
  exit 0
fi

echo "Installing new certificate on $UDM_HOST"
# Keep the UDM's original self-signed pair once, as a rollback.
udm "[ -e $DIR/unifi-core.crt.orig ] || { cp -p $DIR/unifi-core.crt $DIR/unifi-core.crt.orig && cp -p $DIR/unifi-core.key $DIR/unifi-core.key.orig; }"
# Write to .new files, then copy over the originals so their owner and mode
# stay as UniFi OS set them.
udm "umask 077; cat > $DIR/unifi-core.crt.new" < /cert/tls.crt
udm "umask 077; cat > $DIR/unifi-core.key.new" < /cert/tls.key
udm "cp $DIR/unifi-core.crt.new $DIR/unifi-core.crt && cp $DIR/unifi-core.key.new $DIR/unifi-core.key && rm $DIR/unifi-core.crt.new $DIR/unifi-core.key.new && systemctl restart unifi-core"

# Check that 443 now serves the new certificate; fail the Job otherwise.
expected=$(openssl x509 -in /cert/tls.crt -noout -fingerprint -sha256)
for i in $(seq 1 30); do
  sleep 10
  served=$(echo | openssl s_client -connect "$UDM_HOST:443" -servername "$UDM_NAME" 2>/dev/null \
    | openssl x509 -noout -fingerprint -sha256 2>/dev/null || true)
  if [ "$served" = "$expected" ]; then
    echo "UDM serves the new certificate: $expected"
    exit 0
  fi
done
echo "UDM still not serving the new certificate after 5 minutes (served: ${served:-nothing})" >&2
exit 1
