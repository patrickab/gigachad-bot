# `scripts`

Maintenance and helper scripts: databases, machine settings and jobs, the web UI, copied types, test temp folders.

The database setup starts PostgreSQL in Docker; when no password is stored or set in the environment, it asks first and then creates one, but refuses if a development database already exists. `run.sh`, the development launcher, calls it when no development password is set. Refilling copies production's data into the development database, which it drops first without asking. The frontend keeps a committed copy of what the agent factory publishes, so that a build does not depend on what is installed. A sync script writes that copy from `packages/agent-factory` of the same checkout, and the check pipeline runs it with `--check` to fail on a stale copy. Two scripts serve production: a deploy compresses the freshly built web UI before switching to it, and stored canvases and chats from older versions can be shrunk once per database, which only reports what it would save unless told to apply it. Every `bun test` run started at the root or in a folder with bun tests preloads a script that gives it a temp folder of its own and removes it afterwards.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`compact_stored_data.py`](scripts/compact_stored_data.py.md)   | Shrinks what older versions stored: `compact_stored_data.py [--apply --backup &lt;fresh dump>]`, once per database. |
| [`compress_ui.py`](scripts/compress_ui.py.md)                   | Prepares a freshly built web UI for transfer by writing compressed copies of its files before a deploy serves it. |
| [`dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md)         | Replaces the development database with a copy of production's, to try things on real data. |
| [`machine-job.sh`](scripts/machine-job.sh.md)                   | Runs a project's long job in a reserved terminal session on this or another machine and follows its log. |
| [`machine-settings.sh`](scripts/machine-settings.sh.md)         | Shell entry that prints this machine's settings, such as its name and core count, for scripts and services. |
| [`setup-postgres.sh`](scripts/setup-postgres.sh.md)             | Sets up the local development database: creates its password if needed and starts PostgreSQL in Docker. |
| [`sync-factory-answers.sh`](scripts/sync-factory-answers.sh.md) | Writes the frontend's copies of the factory's answer types, samples, detail texts and action lists, or checks them. |
| [`test-run-folder.ts`](scripts/test-run-folder.ts.md)           | Gives every bun test run a temp folder of its own and removes it, with the processes the run left behind. |

## Entry points

- [`scripts/dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md) — Command `scripts/dev-db-from-prod.sh`
- [`scripts/setup-postgres.sh`](scripts/setup-postgres.sh.md) — Command `scripts/setup-postgres.sh`

## Imports from

- [`src/lib/assistant/`](src/lib/assistant.md)
- [`src/lib/content/`](src/lib/content.md)
- [`src/lib/foundation/`](src/lib/foundation.md)
- [`src/lib/storage/`](src/lib/storage.md)

## Imported by

- [`packages/agent-factory/src/`](packages/agent-factory/src.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runFolder`](scripts/test-run-folder.ts.md#interface-runFolder) | constant | ×1 | ×5 |  | `scripts/test-run-folder.ts:70` |

**`runFolder`** · `scripts/test-run-folder.ts:70` · constant · ×1 files · ×5 uses

```ts
export const runFolder
```
