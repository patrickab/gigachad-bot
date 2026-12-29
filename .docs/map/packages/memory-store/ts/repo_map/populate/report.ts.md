# `packages/memory-store/ts/repo_map/populate/report.ts`

Formats what `repo-map populate` prints: the preview of a dry run and the final report of a run.

Consumes:
- The groups and outcomes of the notes and overviews passes, file counts before and after, and the result of the render
- The plan or outcome of a check, in which scouts compare existing notes or overviews with the source
- The exploring passes that ran or would run, each with its plan or outcome, which the pass itself words
- The finished report of the exploration (the store of those findings) the run worked in, or null

Provides:
- Text that names the missed, skipped and oversized paths and the scout failures of a pass, with its time and cost
- For a check: the pages checked, skipped, left unchecked or not checkable, and each correction and wrong documentation with its evidence
- The place of the exploring passes' sections: after the checks, in the order given
- Corrections counted per kind of error, so that patterns show

Invariants:
- Pure: no file access
- A pass or check that did not run has no section
- The exploration's report is the last thing printed and is not changed

Facts:
- A check's count of findings includes those of a scout collected from an earlier run, which go to the exploration that scout was started for
- A check shows its number of findings only in an exploring run, or when it stored some for a scout collected from an earlier run
- The scout count of a check includes scouts collected from an earlier, aborted run
- In a dry run every pass is planned from the map and the exploration as they are now
- Texts written by scouts, such as claims and reasons, are put on one line each, because line breaks in them would break the layout
- An empty correction is shown as a deleted claim

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/checks/types.ts`](../checks/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](../explore/types.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/report-lines.ts`](../scouting/report-lines.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CheckSummary`](#interface-CheckSummary) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/report.ts:44-46` |
| [`ExploringPlan`](#interface-ExploringPlan) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/populate/report.ts:54-57` |
| [`ExploringSummary`](#interface-ExploringSummary) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/populate/report.ts:48-52` |
| [`FileCounts`](#interface-FileCounts) | interface | ×1 | ×2 | A snapshot's files counted per state and by whether they have a note. | `packages/memory-store/ts/repo_map/populate/report.ts:32-36` |
| [`PassSummary`](#interface-PassSummary) | interface | ×1 | ×1 | Outcomes in run order. | `packages/memory-store/ts/repo_map/populate/report.ts:39-42` |
| [`dryRunListing`](#interface-dryRunListing) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/report.ts:100-112` |
| [`runReport`](#interface-runReport) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/report.ts:114-137` |
| [`DryRunSummary`](#interface-DryRunSummary) | interface | ×0 | ×0 | A pass that would not run is null. | `packages/memory-store/ts/repo_map/populate/report.ts:80-89` |
| [`RunSummary`](#interface-RunSummary) | interface | ×0 | ×0 | A pass that did not run is null. | `packages/memory-store/ts/repo_map/populate/report.ts:60-77` |
| [`StateCounts`](#interface-StateCounts) | type | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/report.ts:29` |

<a id="interface-CheckSummary"></a>

**`CheckSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:44-46` · interface · ×1 files · ×1 uses

```ts
export interface CheckSummary extends CheckOutcome
```

<a id="interface-ExploringPlan"></a>

**`ExploringPlan`** · `packages/memory-store/ts/repo_map/populate/report.ts:54-57` · interface · ×1 files · ×2 uses

```ts
export interface ExploringPlan
```

<a id="interface-ExploringSummary"></a>

**`ExploringSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:48-52` · interface · ×1 files · ×2 uses

```ts
export interface ExploringSummary
```

<a id="interface-FileCounts"></a>

**`FileCounts`** · `packages/memory-store/ts/repo_map/populate/report.ts:32-36` · interface · ×1 files · ×2 uses

```ts
export interface FileCounts
```

A snapshot's files counted per state and by whether they have a note.

<a id="interface-PassSummary"></a>

**`PassSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:39-42` · interface · ×1 files · ×1 uses

```ts
export interface PassSummary<Outcome>
```

Outcomes in run order.

<a id="interface-dryRunListing"></a>

**`dryRunListing`** · `packages/memory-store/ts/repo_map/populate/report.ts:100-112` · function · ×1 files · ×1 uses

```ts
export function dryRunListing(summary: DryRunSummary): string
```

<a id="interface-runReport"></a>

**`runReport`** · `packages/memory-store/ts/repo_map/populate/report.ts:114-137` · function · ×1 files · ×1 uses

```ts
export function runReport(summary: RunSummary): string
```

<a id="interface-DryRunSummary"></a>

**`DryRunSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:80-89` · interface · ×0 files · ×0 uses

```ts
export interface DryRunSummary
```

A pass that would not run is null.

<a id="interface-RunSummary"></a>

**`RunSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:60-77` · interface · ×0 files · ×0 uses

```ts
export interface RunSummary
```

A pass that did not run is null.

<a id="interface-StateCounts"></a>

**`StateCounts`** · `packages/memory-store/ts/repo_map/populate/report.ts:29` · type · ×0 files · ×0 uses

```ts
export type StateCounts
```
