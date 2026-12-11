#!/usr/bin/env bash
# Restore a backup made by scripts/backup.sh into a running stack. This REPLACES the current database and
# tenant files. Usage: scripts/restore.sh backups/<timestamp> --yes
set -euo pipefail
cd "$(dirname "$0")/.."
dir="${1:?usage: scripts/restore.sh <backup-dir> --yes}"
[ "${2:-}" = "--yes" ] || { echo "Refusing to overwrite data without --yes"; exit 1; }
( cd "$dir" && shasum -a 256 -c SHA256SUMS )
COMPOSE=(docker compose -f deploy/docker-compose.prod.yml)
[ -n "${COMPOSE_EXTRA_FILE:-}" ] && COMPOSE+=(-f "$COMPOSE_EXTRA_FILE")
COMPOSE+=(--env-file "${ENV_FILE:-deploy/.env.production}")
"${COMPOSE[@]}" stop triage-api triage-web
"${COMPOSE[@]}" exec -T db pg_restore -U triage -d triage --clean --if-exists --no-owner < "$dir/triage.pgdump"
"${COMPOSE[@]}" run --rm --no-deps -T --entrypoint sh triage-api -c 'rm -rf /app/data/tenants/* && tar -C /app/data -xzf -' < "$dir/tenants.tar.gz"
"${COMPOSE[@]}" start triage-api triage-web
echo "restored from $dir"
