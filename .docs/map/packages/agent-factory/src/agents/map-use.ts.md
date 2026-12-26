# `packages/agent-factory/src/agents/map-use.ts`

Logs, per plan, how agents were given, read and wrote the repository map, and keeps the plan's map report.

The log shows whether the repository map is worth its cost: which overviews agents received, whether these were current, and what agents wrote back. The map tools, the launch contexts and the end of a task's round, which confirms moved files' notes by itself, add to it; the plan report reads it and stores its summary so views need not replay the log.

Consumes:
- Uses reported by launch contexts, by the map read and write tools and by the task flow for notes it confirms itself
- The plan's folder in the memory store

Provides:
- The ordered list of a plan's map uses
- The last written map report of a plan, null before any

Invariants:
- Nothing is recorded without a plan or when the plan has no store folder; recording is silently skipped
- The writer of a log item is the agent's role, which readers take back as the role

State:
- `<memory store root>/<plan>/run/map-use.jsonl`: one item per use
- `<memory store root>/<plan>/run/map-report.json`: the summary, replaced whole

Facts:
- File-note writes are logged, but no number of the map report counts them
- A directory the map calls unexplored is logged as having no overview

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](context-map.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`recordMapUse`](#interface-recordMapUse) | function | ×6 | ×9 | Append `uses` to `plan`'s log, one append per role; nothing without a plan or its store folder. | `packages/agent-factory/src/agents/map-use.ts:50-59` |
| [`MapReport`](#interface-MapReport) | type | ×4 | ×8 | The plan's use of the repository map (contract plans-report). | `packages/agent-factory/src/agents/map-use.ts:76-84` |
| [`MapUse`](#interface-MapUse) | type | ×2 | ×2 |  | `packages/agent-factory/src/agents/map-use.ts:28-31` |
| [`directoryOverviewState`](#interface-directoryOverviewState) | function | ×2 | ×2 | A map view's `DirectoryState` as this log records it. | `packages/agent-factory/src/agents/map-use.ts:22-24` |
| [`MapUseEntry`](#interface-MapUseEntry) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:32` |
| [`NoteOutcome`](#interface-NoteOutcome) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:26` |
| [`OverviewState`](#interface-OverviewState) | type | ×1 | ×1 | Of a directory's overview at the moment of use: none = the directory has no overview. | `packages/agent-factory/src/agents/map-use.ts:19` |
| [`readMapReport`](#interface-readMapReport) | function | ×1 | ×1 | The map report last written for `store`; null before any. | `packages/agent-factory/src/agents/map-use.ts:89-92` |
| [`readMapUse`](#interface-readMapUse) | function | ×1 | ×1 | The uses of `plan`, oldest first. | `packages/agent-factory/src/agents/map-use.ts:62-73` |
| [`writeMapReport`](#interface-writeMapReport) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:94-96` |

<a id="interface-recordMapUse"></a>

**`recordMapUse`** · `packages/agent-factory/src/agents/map-use.ts:50-59` · function · ×6 files · ×9 uses

```ts
export async function recordMapUse(plan: string | null, uses: readonly MapUse[]): Promise<void>
```

Append `uses` to `plan`'s log, one append per role; nothing without a plan or its store folder.

<a id="interface-MapReport"></a>

**`MapReport`** · `packages/agent-factory/src/agents/map-use.ts:76-84` · type · ×4 files · ×8 uses

```ts
export type MapReport
```

The plan's use of the repository map (contract plans-report).

<a id="interface-MapUse"></a>

**`MapUse`** · `packages/agent-factory/src/agents/map-use.ts:28-31` · type · ×2 files · ×2 uses

```ts
export type MapUse
```

<a id="interface-directoryOverviewState"></a>

**`directoryOverviewState`** · `packages/agent-factory/src/agents/map-use.ts:22-24` · function · ×2 files · ×2 uses

```ts
export function directoryOverviewState(state: DirectoryState): OverviewState
```

A map view's `DirectoryState` as this log records it.

<a id="interface-MapUseEntry"></a>

**`MapUseEntry`** · `packages/agent-factory/src/agents/map-use.ts:32` · type · ×1 files · ×1 uses

```ts
export type MapUseEntry
```

<a id="interface-NoteOutcome"></a>

**`NoteOutcome`** · `packages/agent-factory/src/agents/map-use.ts:26` · type · ×1 files · ×1 uses

```ts
export type NoteOutcome
```

<a id="interface-OverviewState"></a>

**`OverviewState`** · `packages/agent-factory/src/agents/map-use.ts:19` · type · ×1 files · ×1 uses

```ts
export type OverviewState
```

Of a directory's overview at the moment of use: none = the directory has no overview.

<a id="interface-readMapReport"></a>

**`readMapReport`** · `packages/agent-factory/src/agents/map-use.ts:89-92` · function · ×1 files · ×1 uses

```ts
export async function readMapReport(store: string): Promise<MapReport | null>
```

The map report last written for `store`; null before any.

<a id="interface-readMapUse"></a>

**`readMapUse`** · `packages/agent-factory/src/agents/map-use.ts:62-73` · function · ×1 files · ×1 uses

```ts
export async function readMapUse(plan: string): Promise<MapUseEntry[]>
```

The uses of `plan`, oldest first.

<a id="interface-writeMapReport"></a>

**`writeMapReport`** · `packages/agent-factory/src/agents/map-use.ts:94-96` · function · ×1 files · ×1 uses

```ts
export async function writeMapReport(store: string, report: MapReport): Promise<void>
```
