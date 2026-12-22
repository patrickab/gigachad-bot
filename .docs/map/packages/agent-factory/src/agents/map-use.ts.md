# `packages/agent-factory/src/agents/map-use.ts`

The map-use log of a plan: one line per map delivery (launch contexts), read (`map_read`) and write (`map_write`).

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](context-map.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](../pi/map-tools.ts.md)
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
| [`recordMapUse`](#interface-recordMapUse) | function | ×6 | ×9 | Append `uses` to `plan`'s log, one append per role; nothing without a plan or its store folder. | `packages/agent-factory/src/agents/map-use.ts:54-63` |
| [`MapReport`](#interface-MapReport) | type | ×4 | ×8 | The plan's use of the repository map (contract plans-report). | `packages/agent-factory/src/agents/map-use.ts:80-88` |
| [`MapUse`](#interface-MapUse) | type | ×2 | ×2 |  | `packages/agent-factory/src/agents/map-use.ts:32-35` |
| [`directoryOverviewState`](#interface-directoryOverviewState) | function | ×2 | ×2 | A map view's `DirectoryState` as this log records it. | `packages/agent-factory/src/agents/map-use.ts:26-28` |
| [`MapUseEntry`](#interface-MapUseEntry) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:36` |
| [`NoteOutcome`](#interface-NoteOutcome) | type | ×1 | ×2 |  | `packages/agent-factory/src/agents/map-use.ts:30` |
| [`OverviewState`](#interface-OverviewState) | type | ×1 | ×1 | Of a directory's overview at the moment of use: none = the directory has no overview. | `packages/agent-factory/src/agents/map-use.ts:19` |
| [`readMapReport`](#interface-readMapReport) | function | ×1 | ×1 | The map report last written for `store`; null before any. | `packages/agent-factory/src/agents/map-use.ts:93-96` |
| [`readMapUse`](#interface-readMapUse) | function | ×1 | ×1 | The uses of `plan`, oldest first. | `packages/agent-factory/src/agents/map-use.ts:66-77` |
| [`writeMapReport`](#interface-writeMapReport) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:98-100` |
| [`overviewState`](#interface-overviewState) | function | ×0 | ×0 |  | `packages/agent-factory/src/agents/map-use.ts:20-23` |

<a id="interface-recordMapUse"></a>

**`recordMapUse`** · `packages/agent-factory/src/agents/map-use.ts:54-63` · function · ×6 files · ×9 uses

```ts
export async function recordMapUse(plan: string | null, uses: readonly MapUse[]): Promise<void>
```

Append `uses` to `plan`'s log, one append per role; nothing without a plan or its store folder.

<a id="interface-MapReport"></a>

**`MapReport`** · `packages/agent-factory/src/agents/map-use.ts:80-88` · type · ×4 files · ×8 uses

```ts
export type MapReport
```

The plan's use of the repository map (contract plans-report).

<a id="interface-MapUse"></a>

**`MapUse`** · `packages/agent-factory/src/agents/map-use.ts:32-35` · type · ×2 files · ×2 uses

```ts
export type MapUse
```

<a id="interface-directoryOverviewState"></a>

**`directoryOverviewState`** · `packages/agent-factory/src/agents/map-use.ts:26-28` · function · ×2 files · ×2 uses

```ts
export function directoryOverviewState(state: DirectoryState): OverviewState
```

A map view's `DirectoryState` as this log records it.

<a id="interface-MapUseEntry"></a>

**`MapUseEntry`** · `packages/agent-factory/src/agents/map-use.ts:36` · type · ×1 files · ×1 uses

```ts
export type MapUseEntry
```

<a id="interface-NoteOutcome"></a>

**`NoteOutcome`** · `packages/agent-factory/src/agents/map-use.ts:30` · type · ×1 files · ×2 uses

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

**`readMapReport`** · `packages/agent-factory/src/agents/map-use.ts:93-96` · function · ×1 files · ×1 uses

```ts
export async function readMapReport(store: string): Promise<MapReport | null>
```

The map report last written for `store`; null before any.

<a id="interface-readMapUse"></a>

**`readMapUse`** · `packages/agent-factory/src/agents/map-use.ts:66-77` · function · ×1 files · ×1 uses

```ts
export async function readMapUse(plan: string): Promise<MapUseEntry[]>
```

The uses of `plan`, oldest first.

<a id="interface-writeMapReport"></a>

**`writeMapReport`** · `packages/agent-factory/src/agents/map-use.ts:98-100` · function · ×1 files · ×1 uses

```ts
export async function writeMapReport(store: string, report: MapReport): Promise<void>
```

<a id="interface-overviewState"></a>

**`overviewState`** · `packages/agent-factory/src/agents/map-use.ts:20-23` · function · ×0 files · ×0 uses

```ts
export function overviewState(overview: Overview | null): OverviewState
```
