# `packages/memory-store/ts/repo_map/explore/records.ts`

Remembers which agent explored what in a repository, so later runs skip finished work and collect open work.

Consumes:
- The log of scouting jobs, which stores the records in the repository's map store

Provides:
- Open and settled scouts of one exploration, in the order they were started
- Whether a scout is known to any exploration of the repository

Invariants:
- A scout id is unique over the whole log, across explorations; recording it twice throws
- A scout is open until its settlement is filled in one append; settling one that is not open throws
- The log is read before each append, so a malformed log fails the write and is not rewritten

State:
- `exploration-scouts.jsonl` in the repository's store directory, one item per scout, shared by the repository's explorations

Facts:
- It holds which scout worked on what, and the workflow lists they made; findings, impacts and statuses live in the exploration itself

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/job-log.ts`](../scouting/job-log.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](workflow-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readScoutLog`](#interface-readScoutLog) | function | ×3 | ×4 | The open and the settled scouts of `exploration`, each in the order they were started. | `packages/memory-store/ts/repo_map/explore/records.ts:37-46` |
| [`isScoutRecorded`](#interface-isScoutRecorded) | function | ×1 | ×1 | Whether the log holds the scout, open or settled, for any exploration. | `packages/memory-store/ts/repo_map/explore/records.ts:49-52` |
| [`recordStartedScout`](#interface-recordStartedScout) | function | ×1 | ×1 | Remember a scout as open; throws when the log already holds it, for whatever exploration. | `packages/memory-store/ts/repo_map/explore/records.ts:55-57` |
| [`settleScout`](#interface-settleScout) | function | ×1 | ×1 | Close the started scout; throws when it is not open. | `packages/memory-store/ts/repo_map/explore/records.ts:60-62` |

<a id="interface-readScoutLog"></a>

**`readScoutLog`** · `packages/memory-store/ts/repo_map/explore/records.ts:37-46` · function · ×3 files · ×4 uses

```ts
export async function readScoutLog(store: ResolvedStore, exploration: string): Promise<{ open: StartedScout[]; settled: SettledScout[] }>
```

The open and the settled scouts of `exploration`, each in the order they were started.

<a id="interface-isScoutRecorded"></a>

**`isScoutRecorded`** · `packages/memory-store/ts/repo_map/explore/records.ts:49-52` · function · ×1 files · ×1 uses

```ts
export async function isScoutRecorded(store: ResolvedStore, scoutId: string): Promise<boolean>
```

Whether the log holds the scout, open or settled, for any exploration.

<a id="interface-recordStartedScout"></a>

**`recordStartedScout`** · `packages/memory-store/ts/repo_map/explore/records.ts:55-57` · function · ×1 files · ×1 uses

```ts
export async function recordStartedScout(store: ResolvedStore, { scoutId, exploration, job }: StartedScout): Promise<void>
```

Remember a scout as open; throws when the log already holds it, for whatever exploration.

<a id="interface-settleScout"></a>

**`settleScout`** · `packages/memory-store/ts/repo_map/explore/records.ts:60-62` · function · ×1 files · ×1 uses

```ts
export async function settleScout(store: ResolvedStore, { scoutId, failure, workflows }: Omit<SettledScout, "exploration" | "job">): Promise<void>
```

Close the started scout; throws when it is not open.
