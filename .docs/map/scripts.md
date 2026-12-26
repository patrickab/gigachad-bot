# `scripts`

Maintenance and helper commands: the development database, machine settings and jobs, and the factory's copied types.

The database setup starts PostgreSQL in Docker; when no password is stored or set in the environment, it asks first and then creates one, but refuses if a development database already exists. `run.sh`, the development launcher, calls it when no development password is set. Refilling copies production's data into the development database, which it drops first without asking. The frontend keeps a committed copy of what the agent factory publishes, so that a build does not depend on what is installed. A sync script writes that copy from `packages/agent-factory` of the same checkout, and the check pipeline runs it with `--check` to fail on a stale copy.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`compact_stored_data.py`](scripts/compact_stored_data.py.md)   | Shrinks what older versions stored: `compact_stored_data.py [--apply --backup &lt;fresh dump>]`, once per database. |
| [`compress_ui.py`](scripts/compress_ui.py.md)                   | Prepares a built UI for transfer: `compress_ui.py &lt;build> [&lt;former build>]`, run by `redeploy.sh` before it switches. |
| [`dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md)         | Replaces the development database with a copy of production's, to try things on real data. |
| [`machine-job.sh`](scripts/machine-job.sh.md)                   | Runs a project's job in a `tmux` or `screen` session reserved by `src/lib/machines.py`, on another machine or on this… |
| [`machine-settings.sh`](scripts/machine-settings.sh.md)         | Prints every setting of this machine, its effective value and where it comes from: one line `&lt;entry> &lt;value> &lt;source>`… |
| [`setup-postgres.sh`](scripts/setup-postgres.sh.md)             | Sets up the local development database: creates its password if needed and starts PostgreSQL in Docker. |
| [`sync-factory-answers.sh`](scripts/sync-factory-answers.sh.md) | Writes the frontend's copies of the factory's answer types, samples, detail texts and action lists, or checks them. |

## Entry points

- [`scripts/dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md) — Command `scripts/dev-db-from-prod.sh`
- [`scripts/setup-postgres.sh`](scripts/setup-postgres.sh.md) — Command `scripts/setup-postgres.sh`

## Imports from

- [`src/lib/`](src/lib.md)
