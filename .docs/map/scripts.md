# `scripts`

Maintenance and helper scripts: databases, machine settings and jobs, the web UI and types generated from schemas.

The database setup starts PostgreSQL in Docker; when no password is stored or set in the environment, it asks first and then creates one, but refuses if a development database already exists. `run.sh`, the development launcher, calls it when no development password is set. Refilling copies production's data into the development database, which it drops first without asking. A sync script first generates, from the answer schemas of the agent factory and genai-host and from the agents' contracts, the backend's Python models and the factory's published types. It then writes the frontend's committed copy of what `packages/agent-factory` of the same checkout publishes (answer types, sample answers, detail texts and action lists), so that a build does not depend on what is installed, and last the tables by which the frontend checks those answers; the check pipeline runs it with `--check` to fail on a stale file. Two scripts serve production: a deploy compresses the freshly built web UI before switching to it, and a weekly timer backs up the database, keeping the newest three backups. A long job runs through `machine-job.sh` in a terminal session reserved on this or another machine; how reserved sessions are found lies in `machine-sessions.sh`, which the backend's machine reservation reads too.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                                        | Description |
| --------------------------------------------------------------------------- | --- |
| [`backup-production-database.sh`](scripts/backup-production-database.sh.md) | Backs up the production database to the user's home folder and keeps the newest three backups. |
| [`compress_ui.py`](scripts/compress_ui.py.md)                               | Prepares a freshly built web UI for transfer by writing compressed copies of its files before a deploy serves it. |
| [`dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md)                     | Replaces the development database with a copy of production's, to try things on real data. |
| [`machine-job.sh`](scripts/machine-job.sh.md)                               | Runs a project's long job in a reserved terminal session on this or another machine and follows its log. |
| [`machine-sessions.sh`](scripts/machine-sessions.sh.md)                     | Shell functions that find the tmux and screen sessions gigachad reserves for jobs on a machine. |
| [`machine-settings.sh`](scripts/machine-settings.sh.md)                     | Shell entry that prints this machine's settings, or whether it is short of CPU or memory, for other programs. |
| [`setup-postgres.sh`](scripts/setup-postgres.sh.md)                         | Sets up the local development database: creates its password if needed and starts PostgreSQL in Docker. |
| [`sync-factory-answers.sh`](scripts/sync-factory-answers.sh.md)             | Writes the files generated from the factory's and genai-host's answer sources, or checks that they are current. |

## Entry points

- [`scripts/backup-production-database.sh`](scripts/backup-production-database.sh.md) — Weekly production database backup, also run by hand
- [`scripts/dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md) — Command `scripts/dev-db-from-prod.sh`
- [`scripts/setup-postgres.sh`](scripts/setup-postgres.sh.md) — Command `scripts/setup-postgres.sh`
