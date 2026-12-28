#!/usr/bin/env bash
# Backs production's database up into ~/backups/gigachad and keeps the newest three backups.
# An older one is deleted only once the new one was read back whole, so a failed run costs none.
# Usage: scripts/backup-production-database.sh   (weekly by deploy/gigachad-bot-backup.timer)
set -euo pipefail
umask 077

readonly container=gigachad-prod-postgres-1
readonly backup_dir="$HOME/backups/gigachad"
readonly kept_backups=3

backup="$backup_dir/prod-gigachad-$(date +%Y%m%d-%H%M%S).dump"
unverified="$backup.partial"

mkdir -p "$backup_dir"
trap 'rm -f -- "$unverified"' EXIT
docker exec "$container" pg_dump -U "$(whoami)" -d gigachad -Fc >"$unverified"
docker exec -i "$container" pg_restore -f /dev/null <"$unverified"
mv -- "$unverified" "$backup"

# The time in the names sorts them by age
backups=("$backup_dir"/prod-gigachad-*.dump)
outdated_count=$((${#backups[@]} - kept_backups))
if ((outdated_count > 0)); then
    rm -- "${backups[@]:0:outdated_count}"
fi
printf 'Backed up to %s (%s)\n' "$backup" "$(du -h -- "$backup" | cut -f1)"
