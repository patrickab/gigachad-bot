# `packages/memory-store/ts/repo_map/populate/report.ts`

Formats what `repo-map populate` prints on stdout: the dry-run listing and the report of a run (pure).

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-views.ts`](overview-views.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileCounts`](#interface-FileCounts) | interface | ×1 | ×2 | A snapshot's files counted per state and by whether they have a note. | `packages/memory-store/ts/repo_map/populate/report.ts:23-27` |
| [`PassSummary`](#interface-PassSummary) | interface | ×1 | ×1 | What one pass of a run did; outcomes in run order. | `packages/memory-store/ts/repo_map/populate/report.ts:30-33` |
| [`dryRunListing`](#interface-dryRunListing) | function | ×1 | ×1 | Per pass that would run its groups; the overviews groups marked as an estimate; then the files no scout gets. | `packages/memory-store/ts/repo_map/populate/report.ts:71-80` |
| [`runReport`](#interface-runReport) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/report.ts:82-100` |
| [`DryRunSummary`](#interface-DryRunSummary) | interface | ×0 | ×0 | The groups a dry run would start per pass; a pass that would not run is null. | `packages/memory-store/ts/repo_map/populate/report.ts:50-55` |
| [`RunSummary`](#interface-RunSummary) | interface | ×0 | ×0 | Everything a run's report shows; a pass that did not run is null. | `packages/memory-store/ts/repo_map/populate/report.ts:36-47` |
| [`StateCounts`](#interface-StateCounts) | type | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/report.ts:20` |

<a id="interface-FileCounts"></a>

**`FileCounts`** · `packages/memory-store/ts/repo_map/populate/report.ts:23-27` · interface · ×1 files · ×2 uses

```ts
export interface FileCounts
```

A snapshot's files counted per state and by whether they have a note.

<a id="interface-PassSummary"></a>

**`PassSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:30-33` · interface · ×1 files · ×1 uses

```ts
export interface PassSummary<Outcome>
```

What one pass of a run did; outcomes in run order.

<a id="interface-dryRunListing"></a>

**`dryRunListing`** · `packages/memory-store/ts/repo_map/populate/report.ts:71-80` · function · ×1 files · ×1 uses

```ts
export function dryRunListing(summary: DryRunSummary): string
```

Per pass that would run its groups; the overviews groups marked as an estimate; then the files no scout gets.

<a id="interface-runReport"></a>

**`runReport`** · `packages/memory-store/ts/repo_map/populate/report.ts:82-100` · function · ×1 files · ×1 uses

```ts
export function runReport(summary: RunSummary): string
```

<a id="interface-DryRunSummary"></a>

**`DryRunSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:50-55` · interface · ×0 files · ×0 uses

```ts
export interface DryRunSummary
```

The groups a dry run would start per pass; a pass that would not run is null.

<a id="interface-RunSummary"></a>

**`RunSummary`** · `packages/memory-store/ts/repo_map/populate/report.ts:36-47` · interface · ×0 files · ×0 uses

```ts
export interface RunSummary
```

Everything a run's report shows; a pass that did not run is null.

<a id="interface-StateCounts"></a>

**`StateCounts`** · `packages/memory-store/ts/repo_map/populate/report.ts:20` · type · ×0 files · ×0 uses

```ts
export type StateCounts
```
