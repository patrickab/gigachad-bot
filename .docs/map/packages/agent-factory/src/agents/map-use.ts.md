# `packages/agent-factory/src/agents/map-use.ts`

Logs how agents were given, read and wrote the repository map, and keeps each plan's map report.

The log shows whether the repository map is worth its cost: which directory and file views agents and supervisors received, at what level and whether their text was current, and what agents wrote back. The map tools, the launch contexts and the end of a task's round, which confirms carried notes and overviews by itself, add to it; the plan report reads it and stores its summary so views need not replay the log.

Consumes:
- Uses reported by launch contexts, by the map read and write tools and by the task flow for notes and overviews it confirms itself
- The plan's folder in the memory store, and the factory home for work without one

Provides:
- The ordered map uses of a plan, or of all work without a plan store
- Lines of older releases answered in today's shape: directory uses with no level
- The last written map report of a plan, null before any

Invariants:
- Recording never throws: a failed write is reported as a tool failure of the factory and the caller goes on
- The writer of a log item is the user's role, which readers take back as the role

State:
- `<memory store root>/<plan>/run/map-use.jsonl`: one item per use of a plan with a store folder
- `<factory home>/map-use/<UTC day>.jsonl`: the uses of all other work, standalone tasks and supervisor reads among them
- `<memory store root>/<plan>/run/map-report.json`: the summary, replaced whole

Facts:
- Work without a plan is split into one file per day because an append reads its whole file
- A supervisor's use carries an empty `run`, so a delivery to another role must not be recorded with one
- A directory or file the map calls unexplored is logged with state `none`; usage reads and test paths have a null state

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/agents/changed-exports.ts`](changed-exports.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](context-map.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`recordMapUse`](#interface-recordMapUse) | function | ×7 | ×10 | Append `uses` to `plan`'s log, or to today's file without a plan or its store folder; never throws. | `packages/agent-factory/src/agents/map-use.ts:82-89` |
| [`MapUseTarget`](#interface-MapUseTarget) | type | ×6 | ×11 | The folder or file a use shows: its full repository-relative path ("" = the root); `level` null: written before levels… | `packages/agent-factory/src/agents/map-use.ts:40` |
| [`MapReport`](#interface-MapReport) | type | ×4 | ×8 | The plan's use of the repository map (contract plans-report). | `packages/agent-factory/src/agents/map-use.ts:128-136` |
| [`MapUse`](#interface-MapUse) | type | ×2 | ×2 |  | `packages/agent-factory/src/agents/map-use.ts:54-57` |
| [`MapUser`](#interface-MapUser) | type | ×2 | ×2 | Who used the map: `session` its own session id, `run` the id of what it works for ("" for a supervisor). | `packages/agent-factory/src/agents/map-use.ts:37` |
| [`shownTargets`](#interface-shownTargets) | function | ×2 | ×2 | The directory or file `entry` shows at `level`, none for an unknown one; a test path has no state, as the map keeps no… | `packages/agent-factory/src/agents/map-use.ts:43-52` |
| [`MapUseEntry`](#interface-MapUseEntry) | type | ×1 | ×2 |  | `packages/agent-factory/src/agents/map-use.ts:58` |
| [`NoteOutcome`](#interface-NoteOutcome) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:34` |
| [`mapTextState`](#interface-mapTextState) | function | ×1 | ×1 | A map view's state, of a file or a directory, as this log records it. | `packages/agent-factory/src/agents/map-use.ts:30-32` |
| [`readMapReport`](#interface-readMapReport) | function | ×1 | ×1 | The map report last written for `store`; null before any. | `packages/agent-factory/src/agents/map-use.ts:141-144` |
| [`readMapUse`](#interface-readMapUse) | function | ×1 | ×1 | The uses in `plan`'s file, or with null those of all day files; oldest first. | `packages/agent-factory/src/agents/map-use.ts:104-108` |
| [`writeMapReport`](#interface-writeMapReport) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/map-use.ts:146-148` |
| [`MapTextState`](#interface-MapTextState) | type | ×0 | ×0 | State of the shown text at the moment of use; none = nothing written; null = the use shows no text (usage, tests). | `packages/agent-factory/src/agents/map-use.ts:27` |
| [`MapUseLevel`](#interface-MapUseLevel) | type | ×0 | ×0 | What was rendered; `usage`: who uses a file's exports, no view. | `packages/agent-factory/src/agents/map-use.ts:24` |

<a id="interface-recordMapUse"></a>

**`recordMapUse`** · `packages/agent-factory/src/agents/map-use.ts:82-89` · function · ×7 files · ×10 uses

```ts
export async function recordMapUse(plan: string | null, uses: readonly MapUse[]): Promise<void>
```

Append `uses` to `plan`'s log, or to today's file without a plan or its store folder; never throws.

<a id="interface-MapUseTarget"></a>

**`MapUseTarget`** · `packages/agent-factory/src/agents/map-use.ts:40` · type · ×6 files · ×11 uses

```ts
export type MapUseTarget
```

The folder or file a use shows: its full repository-relative path ("" = the root); `level` null: written before levels were recorded.

<a id="interface-MapReport"></a>

**`MapReport`** · `packages/agent-factory/src/agents/map-use.ts:128-136` · type · ×4 files · ×8 uses

```ts
export type MapReport
```

The plan's use of the repository map (contract plans-report).

<a id="interface-MapUse"></a>

**`MapUse`** · `packages/agent-factory/src/agents/map-use.ts:54-57` · type · ×2 files · ×2 uses

```ts
export type MapUse
```

<a id="interface-MapUser"></a>

**`MapUser`** · `packages/agent-factory/src/agents/map-use.ts:37` · type · ×2 files · ×2 uses

```ts
export type MapUser
```

Who used the map: `session` its own session id, `run` the id of what it works for ("" for a supervisor).

<a id="interface-shownTargets"></a>

**`shownTargets`** · `packages/agent-factory/src/agents/map-use.ts:43-52` · function · ×2 files · ×2 uses

```ts
export function shownTargets(entry: MapViewEntry, level: MapDetail): MapUseTarget[]
```

The directory or file `entry` shows at `level`, none for an unknown one; a test path has no state, as the map keeps no text of it.

<a id="interface-MapUseEntry"></a>

**`MapUseEntry`** · `packages/agent-factory/src/agents/map-use.ts:58` · type · ×1 files · ×2 uses

```ts
export type MapUseEntry
```

<a id="interface-NoteOutcome"></a>

**`NoteOutcome`** · `packages/agent-factory/src/agents/map-use.ts:34` · type · ×1 files · ×1 uses

```ts
export type NoteOutcome
```

<a id="interface-mapTextState"></a>

**`mapTextState`** · `packages/agent-factory/src/agents/map-use.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function mapTextState(state: FileState): MapTextState
```

A map view's state, of a file or a directory, as this log records it.

<a id="interface-readMapReport"></a>

**`readMapReport`** · `packages/agent-factory/src/agents/map-use.ts:141-144` · function · ×1 files · ×1 uses

```ts
export async function readMapReport(store: string): Promise<MapReport | null>
```

The map report last written for `store`; null before any.

<a id="interface-readMapUse"></a>

**`readMapUse`** · `packages/agent-factory/src/agents/map-use.ts:104-108` · function · ×1 files · ×1 uses

```ts
export async function readMapUse(plan: string | null): Promise<MapUseEntry[]>
```

The uses in `plan`'s file, or with null those of all day files; oldest first.

<a id="interface-writeMapReport"></a>

**`writeMapReport`** · `packages/agent-factory/src/agents/map-use.ts:146-148` · function · ×1 files · ×1 uses

```ts
export async function writeMapReport(store: string, report: MapReport): Promise<void>
```

<a id="interface-MapTextState"></a>

**`MapTextState`** · `packages/agent-factory/src/agents/map-use.ts:27` · type · ×0 files · ×0 uses

```ts
export type MapTextState
```

State of the shown text at the moment of use; none = nothing written; null = the use shows no text (usage, tests).

<a id="interface-MapUseLevel"></a>

**`MapUseLevel`** · `packages/agent-factory/src/agents/map-use.ts:24` · type · ×0 files · ×0 uses

```ts
export type MapUseLevel
```

What was rendered; `usage`: who uses a file's exports, no view.
