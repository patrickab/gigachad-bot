# `packages/memory-store/ts/repo_map/scouting/report-lines.ts`

Words the report and dry-run lines that repo-map's scout passes share, such as groups, scout counts and cost.

Consumes:
- The record of each scout run: id, failure and cost

Provides:
- Same wording across the exploring passes and the populate report

Facts:
- The count of scouts includes those collected from an earlier run, and leaves out runs without a scout
- The cost line sums only runs that carried a cost and is absent when none did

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
| [`effortLines`](#interface-effortLines) | function | ×4 | ×4 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:27-33` |
| [`pathListLines`](#interface-pathListLines) | function | ×4 | ×24 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:8-11` |
| [`scoutFailureLines`](#interface-scoutFailureLines) | function | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:39-41` |
| [`findingCountLine`](#interface-findingCountLine) | function | ×3 | ×3 | `findingCount` leaves out findings that were already recorded. | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:23-25` |
| [`leftOverText`](#interface-leftOverText) | function | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:18-20` |
| [`plannedGroupLines`](#interface-plannedGroupLines) | function | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:13-16` |
| [`onOneLine`](#interface-onOneLine) | function | ×2 | ×8 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:4-6` |
| [`costLines`](#interface-costLines) | function | ×1 | ×1 | Empty when no run carried a cost. | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:44-49` |
| [`startedScoutCount`](#interface-startedScoutCount) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:35-37` |

<a id="interface-effortLines"></a>

**`effortLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:27-33` · function · ×4 files · ×4 uses

```ts
export function effortLines(passLabel: string, scoutRuns: readonly ScoutRun[], wallTimeSeconds: number): string[]
```

<a id="interface-pathListLines"></a>

**`pathListLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:8-11` · function · ×4 files · ×24 uses

```ts
export function pathListLines(title: string, paths: readonly string[]): string[]
```

<a id="interface-scoutFailureLines"></a>

**`scoutFailureLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:39-41` · function · ×4 files · ×5 uses

```ts
export function scoutFailureLines(scoutRuns: readonly ScoutRun[]): string[]
```

<a id="interface-findingCountLine"></a>

**`findingCountLine`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:23-25` · function · ×3 files · ×3 uses

```ts
export function findingCountLine(findingCount: number): string
```

`findingCount` leaves out findings that were already recorded.

<a id="interface-leftOverText"></a>

**`leftOverText`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:18-20` · function · ×3 files · ×3 uses

```ts
export function leftOverText({ name, reason }: { name: string; reason: string }): string
```

<a id="interface-plannedGroupLines"></a>

**`plannedGroupLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:13-16` · function · ×3 files · ×3 uses

```ts
export function plannedGroupLines(groups: readonly (readonly string[])[]): string[]
```

<a id="interface-onOneLine"></a>

**`onOneLine`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:4-6` · function · ×2 files · ×8 uses

```ts
export function onOneLine(text: string): string
```

<a id="interface-costLines"></a>

**`costLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:44-49` · function · ×1 files · ×1 uses

```ts
export function costLines(scoutRuns: readonly ScoutRun[]): string[]
```

Empty when no run carried a cost.

<a id="interface-startedScoutCount"></a>

**`startedScoutCount`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function startedScoutCount(scoutRuns: readonly ScoutRun[]): number
```
