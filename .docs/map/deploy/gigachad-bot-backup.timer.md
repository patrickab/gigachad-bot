# `deploy/gigachad-bot-backup.timer`

systemd timer that starts the backup of production's database every Monday at 04:00.
Entry: Weekly backup of production's database

Consumes:
- gigachad-bot-backup.service, the unit of the same name

Provides:
- A weekly backup; a run missed while the machine was off or asleep is made up

## Directory

- [`deploy/`](../deploy.md)
