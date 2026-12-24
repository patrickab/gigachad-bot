# `packages/memory-store/ts/repo_map/populate/overview-views.ts`

Decides which directories need an overview and prepares the text a scout reads to write one.

Scouts (read-only agents) write overviews from the map alone, without opening source. The prepared text therefore holds the map's own view of a directory plus its file notes, its import links and the descriptions of its subdirectories.

Consumes:
- The whole-map snapshot and the map's own rendering of a full directory view

Provides:
- Which directories need an overview, the texts shown to writers and groups of directories near a token target
- A prediction of the directories a run would ask for

Invariants:
- Directory paths follow the map: the root is the empty string, with no leading ./ and no trailing slash
- A group holds consecutive directories in path order; only a single directory larger than the target exceeds it

Facts:
- A free-prose overview without a summary counts as missing and is asked for again
- The prediction adds every ancestor of a directory that needs an overview, because writing a child makes its parent stale
- Token counts are characters divided by four, not measured as in the notes pass
- Files without a note contribute no note section, so overviews are better written after the notes

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/cli/populate.ts`](../cli/populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OverviewGroup`](#interface-OverviewGroup) | interface | ×2 | ×6 | One scout's directories: all of one depth, sorted by path. index: 1-based over the whole pass in run order. | `packages/memory-store/ts/repo_map/populate/overview-views.ts:26-31` |
| [`depthOf`](#interface-depthOf) | function | ×2 | ×5 | The number of segments of a directory path; the root "" is 0. | `packages/memory-store/ts/repo_map/populate/overview-views.ts:43-45` |
| [`estimatedTokens`](#interface-estimatedTokens) | function | ×2 | ×2 | Pure: characters / 4, rounded up. An estimate: this code has no tokenizer and calls none. | `packages/memory-store/ts/repo_map/populate/overview-views.ts:156-158` |
| [`groupDirectories`](#interface-groupDirectories) | function | ×2 | ×2 | Pure: consecutive runs of `directories` (sorted by path, code unit): a directory joins the open run unless the run is… | `packages/memory-store/ts/repo_map/populate/overview-views.ts:161-177` |
| [`readDirectoryViewTexts`](#interface-readDirectoryViewTexts) | function | ×2 | ×5 | The view text of each of `directories` as the map is now: path -> text. | `packages/memory-store/ts/repo_map/populate/overview-views.ts:140-153` |
| [`DEFAULT_OVERVIEW_TARGET_TOKENS`](#interface-DEFAULT_OVERVIEW_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/overview-views.ts:14` |
| [`needsOverview`](#interface-needsOverview) | function | ×1 | ×2 | Whether the directory has no overview, a free-prose one (no summary), or a stale one. | `packages/memory-store/ts/repo_map/populate/overview-views.ts:34-40` |
| [`predictedOverviewCandidates`](#interface-predictedOverviewCandidates) | function | ×1 | ×1 | Pure: the directories a run will ask for, predicted from one snapshot, sorted by path. Every directory that needs an… | `packages/memory-store/ts/repo_map/populate/overview-views.ts:67-78` |
| [`SizedDirectory`](#interface-SizedDirectory) | interface | ×0 | ×0 | A directory of the map with the estimated tokens of its view text; path "" = the root. | `packages/memory-store/ts/repo_map/populate/overview-views.ts:20-23` |

<a id="interface-OverviewGroup"></a>

**`OverviewGroup`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:26-31` · interface · ×2 files · ×6 uses

```ts
export interface OverviewGroup
```

One scout's directories: all of one depth, sorted by path. index: 1-based over the whole pass in run order.

<a id="interface-depthOf"></a>

**`depthOf`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:43-45` · function · ×2 files · ×5 uses

```ts
export function depthOf(directoryPath: string): number
```

The number of segments of a directory path; the root "" is 0.

<a id="interface-estimatedTokens"></a>

**`estimatedTokens`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:156-158` · function · ×2 files · ×2 uses

```ts
export function estimatedTokens(text: string): number
```

Pure: characters / 4, rounded up. An estimate: this code has no tokenizer and calls none.

<a id="interface-groupDirectories"></a>

**`groupDirectories`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:161-177` · function · ×2 files · ×2 uses

```ts
export function groupDirectories(directories: readonly SizedDirectory[], targetTokens: number): SizedDirectory[][]
```

Pure: consecutive runs of `directories` (sorted by path, code unit): a directory joins the open run unless the run is non-empty and adding it would exceed targetTokens.

<a id="interface-readDirectoryViewTexts"></a>

**`readDirectoryViewTexts`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:140-153` · function · ×2 files · ×5 uses

```ts
export async function readDirectoryViewTexts(
  repositoryDir: string,
  directories: readonly string[],
): Promise<Map<string, string>>
```

The view text of each of `directories` as the map is now: path -> text.

<a id="interface-DEFAULT_OVERVIEW_TARGET_TOKENS"></a>

**`DEFAULT_OVERVIEW_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:14` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_OVERVIEW_TARGET_TOKENS
```

<a id="interface-needsOverview"></a>

**`needsOverview`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:34-40` · function · ×1 files · ×2 uses

```ts
export function needsOverview(directory: DirectoryView): boolean
```

Whether the directory has no overview, a free-prose one (no summary), or a stale one.

<a id="interface-predictedOverviewCandidates"></a>

**`predictedOverviewCandidates`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:67-78` · function · ×1 files · ×1 uses

```ts
export function predictedOverviewCandidates(directories: readonly DirectoryView[], isRewrite: boolean): string[]
```

Pure: the directories a run will ask for, predicted from one snapshot, sorted by path.
Every directory that needs an overview and every ancestor of one (a written child makes its parent stale);
with isRewrite every directory.

<a id="interface-SizedDirectory"></a>

**`SizedDirectory`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:20-23` · interface · ×0 files · ×0 uses

```ts
export interface SizedDirectory
```

A directory of the map with the estimated tokens of its view text; path "" = the root.
