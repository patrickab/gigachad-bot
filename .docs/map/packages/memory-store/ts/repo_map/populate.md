# `packages/memory-store/ts/repo_map/populate`

?

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`fan-out.ts`](populate/fan-out.ts.md)               | Has scouts (read-only agents) write the file notes of a populate run, one scout per group of files. |
| [`measure.ts`](populate/measure.ts.md)               | Decides which files a populate run writes notes for and measures how many tokens each one has. |
| [`overview-pass.ts`](populate/overview-pass.ts.md)   | Has scouts (read-only agents) write the directory overviews of a populate run, from the deepest level up. |
| [`overview-views.ts`](populate/overview-views.ts.md) | Decides which directories need an overview and prepares the text a scout reads to write one. |
| [`pack.ts`](populate/pack.ts.md)                     | Packs the source of a group of files into text parts small enough for an agent to read one per call. |
| [`populate.ts`](populate/populate.ts.md)             | Runs `repo-map populate`: fills a repository's map with file notes, then overviews, then renders it. |
| [`report.ts`](populate/report.ts.md)                 | Formats what `repo-map populate` prints: the preview of a dry run and the final report of a run. |
| [`scout-rounds.ts`](populate/scout-rounds.ts.md)     | Starts scouts (read-only agents) through the factory, checks their work and retries once what they missed. |
| [`split.ts`](populate/split.ts.md)                   | Divides the files of a populate run into groups of related files, each about the size one scout can handle. |
| [`types.ts`](populate/types.ts.md)                   | The data shapes the steps of a populate run hand to each other: sizes, groups, packs and scout outcomes. |

## Imports from

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEFAULT_OVERVIEW_TARGET_TOKENS`](populate/overview-views.ts.md#interface-DEFAULT_OVERVIEW_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/overview-views.ts:14` |
| [`DEFAULT_TARGET_TOKENS`](populate/split.ts.md#interface-DEFAULT_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/split.ts:13` |
| [`PassName`](populate/types.ts.md#interface-PassName) | type | ×1 | ×2 | One pass of a run: the notes of files, or the overviews of directories. | `packages/memory-store/ts/repo_map/populate/types.ts:52` |
| [`PopulateOptions`](populate/populate.ts.md#interface-PopulateOptions) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:35-49` |
| [`PreflightError`](populate/populate.ts.md#interface-PreflightError) | class | ×1 | ×1 | A usage or preflight problem, found before any work started. | `packages/memory-store/ts/repo_map/populate/populate.ts:58` |
| [`populate`](populate/populate.ts.md#interface-populate) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:76-92` |

**`DEFAULT_OVERVIEW_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:14` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_OVERVIEW_TARGET_TOKENS
```

**`DEFAULT_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/split.ts:13` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_TARGET_TOKENS
```

**`PassName`** · `packages/memory-store/ts/repo_map/populate/types.ts:52` · type · ×1 files · ×2 uses

```ts
export type PassName
```

One pass of a run: the notes of files, or the overviews of directories.

**`PopulateOptions`** · `packages/memory-store/ts/repo_map/populate/populate.ts:35-49` · interface · ×1 files · ×2 uses

```ts
export interface PopulateOptions
```

**`PreflightError`** · `packages/memory-store/ts/repo_map/populate/populate.ts:58` · class · ×1 files · ×1 uses

```ts
export class PreflightError extends Error
```

A usage or preflight problem, found before any work started.

**`populate`** · `packages/memory-store/ts/repo_map/populate/populate.ts:76-92` · function · ×1 files · ×1 uses

```ts
export async function populate(options: PopulateOptions): Promise<PopulateResult>
```
