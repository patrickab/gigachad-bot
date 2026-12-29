# `deploy/gigachad-bot-backup.service`

systemd service that runs one backup of production's database, started by its weekly timer.

Consumes:
- scripts/backup-production-database.sh of the production checkout ~/git/gigachad-bot-prod

Provides:
- One backup run per start, ended after 30 minutes at most and retried 5 minutes after a failure

Facts:
- The retry is needed because a run made up at boot starts before the backend has started the database
- Starts are limited to 6 in 4 hours, so a backup that keeps failing is given up
- It has no [Install] section: install-systemd-service.sh copies it without enabling it

## Directory

- [`deploy/`](../deploy.md)
