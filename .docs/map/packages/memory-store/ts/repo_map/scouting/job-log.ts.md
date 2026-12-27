# `packages/memory-store/ts/repo_map/scouting/job-log.ts`

The append-only log of agent jobs in a map's store, each open until its result is filled in.

Checks and explorations both record a scout before waiting for it, so an aborted run can collect it later; this holds the shared mechanics, the record types belong to the callers.

Consumes:
- memory-store's Log and the checked store log read

Provides:
- Read all items, record a started scout, settle an open one

Invariants:
- Recording a scout already in the log throws; settling one without an open item throws
- A malformed log fails reads and appends and is never rewritten

Facts:
- The log is read once before an append so that damage surfaces as store_malformed rather than memory-store's own error

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/records.ts`](../checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](../explore/records.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`JobLog`](#interface-JobLog) | class | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/job-log.ts:25-62` |

<a id="interface-JobLog"></a>

**`JobLog`** · `packages/memory-store/ts/repo_map/scouting/job-log.ts:25-62` · class · ×2 files · ×2 uses

```ts
export class JobLog<F extends JobFields>
```
