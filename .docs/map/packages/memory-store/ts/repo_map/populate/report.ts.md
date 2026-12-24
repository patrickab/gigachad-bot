# `packages/memory-store/ts/repo_map/populate/report.ts`

Formats what `repo-map populate` prints: the preview of a dry run and the final report of a run.

Consumes:
- The groups and outcomes of the notes and overviews passes, file counts before and after, and the result of the render
- The plan or outcome of a check, in which scouts compare existing notes or overviews with the source
- The plan or outcome of the workflow, decoupling and judge passes, in which scouts look for problems in the code and judge them
- The finished report of the exploration (the store of those findings) the run worked in, or null

Provides:
- Text that names the missed, skipped and oversized paths and the scout failures of a pass, with its time and cost
- For a check: the pages checked, skipped, left unchecked or not checkable, and each correction and wrong documentation with its evidence
- For the exploring passes: what was done, what had been done before, and what was left over with its reason
- Corrections counted per kind of error, so that patterns show

Invariants:
- Pure: no file access
- A pass or check that did not run has no section
- The exploration's report is the last thing printed and is not changed

Facts:
- Workflows explored before are listed whatever the scope of the run, folders examined before only within it
- Confirmed, rejected and duplicate findings can lie outside the scope, when a judge of an aborted run settled them; unjudged ones cannot
- Finding counts hold only what this run added; a check's count includes findings of a scout collected from an earlier run, which go to the exploration that scout was started for
- A check shows its number of findings only in an exploring run, or when it stored some for a scout collected from an earlier run
- A scout counts as started only when the factory answered with its id
- The scout count of a check or exploring pass includes scouts collected from an earlier, aborted run
- The cost line appears only when at least one scout reported a cost, and sums only those that did
- When overviews were asked for and none was written, the report names an outdated factory on PATH as the likely cause
- In a dry run every pass is planned from the map and the exploration as they are now
- Texts written by scouts, such as claims, reasons and workflow names, are put on one line each, because line breaks in them would break the layout
- An empty correction is shown as a deleted claim

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/checks/types.ts`](../checks/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](../explore/types.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-views.ts`](overview-views.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DryRunSummary`](#interface-DryRunSummary) | interface | ×1 | ×1 | The groups a dry run would start per pass; a pass that would not run is null. | `packages/memory-store/ts/repo_map/populate/report.ts:89-99` |
| [`FileCounts`](#interface-FileCounts) | interface | ×1 | ×2 | A snapshot's files counted per state and by whether they have a note. | `packages/memory-store/ts/repo_map/populate/report.ts:47-51` |
| [`PassSummary`](#interface-PassSummary) | interface | ×1 | ×1 | What one pass of a run did; outcomes in run order. | `packages/memory-store/ts/repo_map/populate/report.ts:54-57` |
| [`RunSummary`](#interface-RunSummary) | interface | ×1 | ×1 | Everything a run's report shows; a pass that did not run is null. | `packages/memory-store/ts/repo_map/populate/report.ts:68-86` |
| [`TimedOutcome`](#interface-TimedOutcome) | type | ×1 | ×1 | What one exploring pass of a run did. | `packages/memory-store/ts/repo_map/populate/report.ts:65` |
| [`dryRunListing`](#interface-dryRunListing) | function | ×1 | ×1 | Per pass that would run its groups and what no scout gets; all but the notes pass are planned from what is stored now. | `packages/memory-store/ts/repo_map/populate/report.ts:115-129` |
| [`runReport`](#interface-runReport) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/report.ts:131-156` |
| [`CheckSummary`](#interface-CheckSummary) | interface | ×0 | ×0 | What one check of a run did. | `packages/memory-store/ts/repo_map/populate/report.ts:60-62` |
| [`StateCounts`](#interface-StateCounts) | type | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/report.ts:44` |

<a id="interface-DryRunSummary"></a>

**`DryRunSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:89-99` · interface · ×1 files · ×1 uses

```ts
export interface DryRunSummary
```

The groups a dry run would start per pass; a pass that would not run is null.

<a id="interface-FileCounts"></a>

**`FileCounts`** · `packages/memory-store/ts/repo_map/populate/report.ts:47-51` · interface · ×1 files · ×2 uses

```ts
export interface FileCounts
```

A snapshot's files counted per state and by whether they have a note.

<a id="interface-PassSummary"></a>

**`PassSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:54-57` · interface · ×1 files · ×1 uses

```ts
export interface PassSummary<Outcome>
```

What one pass of a run did; outcomes in run order.

<a id="interface-RunSummary"></a>

**`RunSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:68-86` · interface · ×1 files · ×1 uses

```ts
export interface RunSummary
```

Everything a run's report shows; a pass that did not run is null.

<a id="interface-TimedOutcome"></a>

**`TimedOutcome`** · `packages/memory-store/ts/repo_map/populate/report.ts:65` · type · ×1 files · ×1 uses

```ts
export type TimedOutcome<Outcome>
```

What one exploring pass of a run did.

<a id="interface-dryRunListing"></a>

**`dryRunListing`** · `packages/memory-store/ts/repo_map/populate/report.ts:115-129` · function · ×1 files · ×1 uses

```ts
export function dryRunListing(summary: DryRunSummary): string
```

Per pass that would run its groups and what no scout gets; all but the notes pass are planned from what is stored now.

<a id="interface-runReport"></a>

**`runReport`** · `packages/memory-store/ts/repo_map/populate/report.ts:131-156` · function · ×1 files · ×1 uses

```ts
export function runReport(summary: RunSummary): string
```

<a id="interface-CheckSummary"></a>

**`CheckSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:60-62` · interface · ×0 files · ×0 uses

```ts
export interface CheckSummary extends CheckOutcome
```

What one check of a run did.

<a id="interface-StateCounts"></a>

**`StateCounts`** · `packages/memory-store/ts/repo_map/populate/report.ts:44` · type · ×0 files · ×0 uses

```ts
export type StateCounts
```
