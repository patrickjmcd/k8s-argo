#!/usr/bin/env bash
# One-off: creates vaults/Kubernetes/items/postgres-<role> for every app role
# on shared-postgres (core/postgres) and tracearr on timescale, so the roles
# can drop trust auth. Each item holds username/password (read by CNPG's
# passwordSecret) plus the env var(s) that role's app reads, synced into the
# app's namespace as secret pg-<role>. Passwords are generated here and piped
# straight into 1Password (never printed). Existing items are left alone,
# so it is safe to re-run.
#
# Run this BEFORE pushing the commit that references the pg-<role> secrets:
# pods that load a missing secret won't start.
set -euo pipefail

eval "$(op signin)"

PG=shared-postgres-rw.postgres.svc.cluster.local:5432
TS=timescale-rw.timescale.svc.cluster.local:5432

# role|field=template ... ; @PW@ is replaced with the generated password.
ROLES=(
  "mealie|POSTGRES_PASSWORD=@PW@"
  "radarr|RADARR__POSTGRES__PASSWORD=@PW@"
  "sonarr|SONARR__POSTGRES__PASSWORD=@PW@"
  "sportarr|Sportarr__Database__Password=@PW@"
  "prowlarr|PROWLARR__POSTGRES__PASSWORD=@PW@"
  "lidarr|LIDARR__POSTGRES__PASSWORD=@PW@"
  "pocketid|DB_CONNECTION_STRING=postgresql://pocketid:@PW@@$PG/pocketid"
  "outline|DATABASE_URL=postgres://outline:@PW@@$PG/outline"
  "reedme|REEDME_DATABASE_URL=postgres://reedme:@PW@@$PG/reedme?sslmode=disable"
  "n8n|DB_POSTGRESDB_PASSWORD=@PW@"
  "homebox|HBOX_DATABASE_PASSWORD=@PW@"
  "dispatcharr|POSTGRES_PASSWORD=@PW@"
  "romm|DB_PASSWD=@PW@"
  "gitea|GITEA__database__PASSWD=@PW@"
  "spoolman|SPOOLMAN_DB_PASSWORD=@PW@"
  "stubs|DATABASE_URL=postgres://stubs:@PW@@$PG/stubs?sslmode=disable"
  "barista|DATABASE_URL=postgres://barista:@PW@@$PG/barista?sslmode=disable"
  "silo|DATABASE_URL=postgres://silo:@PW@@$PG/silo?sslmode=disable"
  "seerr|DB_PASS=@PW@"
  "backup|PGPASSWORD=@PW@"
  "chirpstack|POSTGRESQL_DSN=postgres://chirpstack:@PW@@$PG/chirpstack?sslmode=disable"
  "tracearr|DATABASE_URL=postgres://tracearr:@PW@@$TS/tracearr"
)

for entry in "${ROLES[@]}"; do
  role=${entry%%|*}
  title="postgres-$role"
  if op item get "$title" --vault Kubernetes >/dev/null 2>&1; then
    echo "exists:  $title"
    continue
  fi
  # Alphanumeric only, so it needs no escaping inside a URL.
  pw=$(openssl rand -base64 48 | tr -dc 'A-Za-z0-9' | cut -c1-32)
  fields=("username=$role" "password=$pw")
  IFS=' ' read -r -a extras <<<"${entry#*|}"
  for f in "${extras[@]}"; do
    fields+=("${f%%=*}[password]=$(printf '%s' "${f#*=}" | sed "s/@PW@/$pw/")")
  done
  op item create --vault Kubernetes --category database --title "$title" "${fields[@]}" >/dev/null
  echo "created: $title"
done
