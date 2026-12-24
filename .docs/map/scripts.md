# `scripts`

Commands run by hand or by other programs: development database, copied factory types, this machine's settings.

The database setup runs once before the app's first start. Refilling copies production's data into the development database, which it drops first without asking. The frontend keeps a committed copy of the types the agent factory answers with, so that a build does not depend on what is installed; nothing reports when that copy is out of date, so it is refreshed here after a factory release changes them. The machine settings command prints what applies on this machine and where each value comes from, in forms that programs can parse too; the work is done by the package machine-settings.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md)         | Replaces the development database with a copy of production's, to try things on real data. |
| [`machine-settings.sh`](scripts/machine-settings.sh.md)         | Prints every setting of this machine, its effective value and where it comes from: one line `&lt;entry> &lt;value> &lt;source>`… |
| [`setup-postgres.sh`](scripts/setup-postgres.sh.md)             | Sets up the local development database: creates its password if needed and starts PostgreSQL in Docker. |
| [`sync-factory-answers.sh`](scripts/sync-factory-answers.sh.md) | Copies the installed agent factory's answer types and action schemas into the frontend. |

## Entry points

- [`scripts/dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md) — Command `scripts/dev-db-from-prod.sh`
- [`scripts/setup-postgres.sh`](scripts/setup-postgres.sh.md) — Command `scripts/setup-postgres.sh`
- [`scripts/sync-factory-answers.sh`](scripts/sync-factory-answers.sh.md) — Command `scripts/sync-factory-answers.sh`
