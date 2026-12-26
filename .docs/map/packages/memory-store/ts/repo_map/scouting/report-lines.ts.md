# `packages/memory-store/ts/repo_map/scouting/report-lines.ts`

The lines every scouting pass words alike in the listing of a dry run and in the report of a run (pure).

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/repo_map/scouting/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](../explore/explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](../populate/report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`effortLines`](#interface-effortLines) | function | ×4 | ×4 | Scouts, wall time and cost of a pass that also collects the scouts an aborted run left open. | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:35-41` |
| [`pathListLines`](#interface-pathListLines) | function | ×4 | ×24 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:15-18` |
| [`scoutFailureLines`](#interface-scoutFailureLines) | function | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:47-49` |
| [`findingCountLine`](#interface-findingCountLine) | function | ×3 | ×3 | Without those an earlier run or an earlier load of the same report had added. | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:30-32` |
| [`leftOverText`](#interface-leftOverText) | function | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:25-27` |
| [`plannedGroupLines`](#interface-plannedGroupLines) | function | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:20-23` |
| [`onOneLine`](#interface-onOneLine) | function | ×2 | ×8 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:11-13` |
| [`costLines`](#interface-costLines) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:51-56` |
| [`startedScoutCount`](#interface-startedScoutCount) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:43-45` |

<a id="interface-effortLines"></a>

**`effortLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:35-41` · function · ×4 files · ×4 uses

```ts
export function effortLines(passLabel: string, scoutRuns: readonly ScoutRun[], wallTimeSeconds: number): string[]
```

Scouts, wall time and cost of a pass that also collects the scouts an aborted run left open.

<a id="interface-pathListLines"></a>

**`pathListLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:15-18` · function · ×4 files · ×24 uses

```ts
export function pathListLines(title: string, paths: readonly string[]): string[]
```

<a id="interface-scoutFailureLines"></a>

**`scoutFailureLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:47-49` · function · ×4 files · ×5 uses

```ts
export function scoutFailureLines(scoutRuns: readonly ScoutRun[]): string[]
```

<a id="interface-findingCountLine"></a>

**`findingCountLine`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:30-32` · function · ×3 files · ×3 uses

```ts
export function findingCountLine(findingCount: number): string
```

Without those an earlier run or an earlier load of the same report had added.

<a id="interface-leftOverText"></a>

**`leftOverText`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:25-27` · function · ×3 files · ×3 uses

```ts
export function leftOverText({ name, reason }: { name: string; reason: string }): string
```

<a id="interface-plannedGroupLines"></a>

**`plannedGroupLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:20-23` · function · ×3 files · ×3 uses

```ts
export function plannedGroupLines(groups: readonly (readonly string[])[]): string[]
```

<a id="interface-onOneLine"></a>

**`onOneLine`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:11-13` · function · ×2 files · ×8 uses

```ts
export function onOneLine(text: string): string
```

<a id="interface-costLines"></a>

**`costLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:51-56` · function · ×1 files · ×1 uses

```ts
export function costLines(scoutRuns: readonly ScoutRun[]): string[]
```

<a id="interface-startedScoutCount"></a>

**`startedScoutCount`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function startedScoutCount(scoutRuns: readonly ScoutRun[]): number
```
