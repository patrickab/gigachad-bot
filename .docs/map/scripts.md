# `scripts`

Maintenance and helper scripts: databases, machine settings and jobs, the web UI and types generated from schemas.

The database setup starts PostgreSQL in Docker; when no password is stored or set in the environment, it asks first and then creates one, but refuses if a development database already exists. `run.sh`, the development launcher, calls it when no development password is set. Refilling copies production's data into the development database, which it drops first without asking. A sync script first generates, from the answer schemas of the agent factory and genai-host and from the agents' contracts, the backend's Python models and the factory's published types. It then writes the frontend's committed copy of what `packages/agent-factory` of the same checkout publishes (answer types, sample answers, detail texts and action lists), so that a build does not depend on what is installed; the check pipeline runs it with `--check` to fail on a stale file. Two scripts serve production: a deploy compresses the freshly built web UI before switching to it, and stored canvases and chats from older versions can be shrunk once per database, which only reports what it would save unless told to apply it. A long job runs through `machine-job.sh` in a terminal session reserved on this or another machine; how reserved sessions are found lies in `machine-sessions.sh`, which the backend's machine reservation reads too.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                                        | Description |
| --------------------------------------------------------------------------- | --- |
| [`backup-production-database.sh`](scripts/backup-production-database.sh.md) | Backs production's database up into ~/backups/gigachad and keeps the newest three backups. An older one is deleted only… |
| [`compact_stored_data.py`](scripts/compact_stored_data.py.md)               | Shrinks what older versions stored: `compact_stored_data.py [--apply --backup &lt;fresh dump>]`, once per database. |
| [`compress_ui.py`](scripts/compress_ui.py.md)                               | Prepares a freshly built web UI for transfer by writing compressed copies of its files before a deploy serves it. |
| [`dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md)                     | Replaces the development database with a copy of production's, to try things on real data. |
| [`machine-job.sh`](scripts/machine-job.sh.md)                               | Runs a project's long job in a reserved terminal session on this or another machine and follows its log. |
| [`machine-sessions.sh`](scripts/machine-sessions.sh.md)                     | shellcheck shell=bash Finds the `tmux` and `screen` sessions gigachad reserves for jobs. `machine-job.sh` and… |
| [`machine-settings.sh`](scripts/machine-settings.sh.md)                     | Shell entry that prints this machine's settings, or whether it is short of CPU or memory, for other programs. |
| [`setup-postgres.sh`](scripts/setup-postgres.sh.md)                         | Sets up the local development database: creates its password if needed and starts PostgreSQL in Docker. |
| [`sync-factory-answers.sh`](scripts/sync-factory-answers.sh.md)             | Writes the files generated from the factory's and genai-host's answer sources, or checks that they are current. |

## Entry points

- [`scripts/dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md) — Command `scripts/dev-db-from-prod.sh`
- [`scripts/setup-postgres.sh`](scripts/setup-postgres.sh.md) — Command `scripts/setup-postgres.sh`

## Imports from

- [`src/lib/assistant/`](src/lib/assistant.md)
- [`src/lib/content/`](src/lib/content.md)
- [`src/lib/foundation/`](src/lib/foundation.md)
- [`src/lib/storage/`](src/lib/storage.md)
