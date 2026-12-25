# `scripts`

Maintenance commands for developers: set up or refill the development database, refresh copied factory types.

The database setup starts PostgreSQL in Docker; when no password is stored or set in the environment, it asks first and then creates one, but refuses if a development database already exists. `run.sh`, the development launcher, calls it when no development password is set. Refilling copies production's data into the development database, which it drops first without asking. The frontend keeps a committed copy of the types the agent factory answers with, so that a build does not depend on what is installed. No check compares that copy with the installed factory; an answer that no longer fits it shows up as a problem line in the running app. So it is refreshed here by hand after a factory release changes them.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md)         | Replaces the development database with a copy of production's, to try things on real data. |
| [`machine-job.sh`](scripts/machine-job.sh.md)                   | Runs a project's job in a `tmux` or `screen` session reserved by `src/lib/machines.py`, on another machine or on this… |
| [`machine-settings.sh`](scripts/machine-settings.sh.md)         | Prints every setting of this machine, its effective value and where it comes from: one line `&lt;entry> &lt;value> &lt;source>`… |
| [`setup-postgres.sh`](scripts/setup-postgres.sh.md)             | Sets up the local development database: creates its password if needed and starts PostgreSQL in Docker. |
| [`sync-factory-answers.sh`](scripts/sync-factory-answers.sh.md) | Copies the installed agent factory's answer types and action schemas into the frontend. |

## Entry points

- [`scripts/dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md) — Command `scripts/dev-db-from-prod.sh`
- [`scripts/setup-postgres.sh`](scripts/setup-postgres.sh.md) — Command `scripts/setup-postgres.sh`
- [`scripts/sync-factory-answers.sh`](scripts/sync-factory-answers.sh.md) — Command `scripts/sync-factory-answers.sh`
