# `packages/memory-store/ts/repo_map/scouting/directory-views.ts`

Prepares what a scout that writes or checks overviews is shown of each directory, and groups directories by size.

Consumes:
- The repository snapshot and map views

Provides:
- One text per directory, with its estimated size, and groups up to a token target

Facts:
- Token figures are an estimate (characters / 4), not a tokenizer count

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](../populate/overview-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`depthOf`](#interface-depthOf) | function | ×2 | ×5 | The number of segments of a directory path; the root "" is 0. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:25-27` |
| [`estimatedTokens`](#interface-estimatedTokens) | function | ×2 | ×2 | Pure: characters / 4, rounded up. An estimate: this code has no tokenizer and calls none. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:111-113` |
| [`groupDirectories`](#interface-groupDirectories) | function | ×2 | ×2 | Pure: consecutive runs of `directories` (sorted by path, code unit): a directory joins the open run unless the run is… | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:116-132` |
| [`readDirectoryViewTexts`](#interface-readDirectoryViewTexts) | function | ×2 | ×5 | The view text of each of `directories` as the map is now: path -> text. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:95-108` |
| [`SizedDirectory`](#interface-SizedDirectory) | interface | ×1 | ×1 | A directory of the map with the estimated tokens of its view text; path "" = the root. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:19-22` |
| [`parentOf`](#interface-parentOf) | function | ×1 | ×1 | The directory holding `path`; the root "" for a top-level path. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:30-33` |

<a id="interface-depthOf"></a>

**`depthOf`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:25-27` · function · ×2 files · ×5 uses

```ts
export function depthOf(directoryPath: string): number
```

The number of segments of a directory path; the root "" is 0.

<a id="interface-estimatedTokens"></a>

**`estimatedTokens`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:111-113` · function · ×2 files · ×2 uses

```ts
export function estimatedTokens(text: string): number
```

Pure: characters / 4, rounded up. An estimate: this code has no tokenizer and calls none.

<a id="interface-groupDirectories"></a>

**`groupDirectories`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:116-132` · function · ×2 files · ×2 uses

```ts
export function groupDirectories(directories: readonly SizedDirectory[], targetTokens: number): SizedDirectory[][]
```

Pure: consecutive runs of `directories` (sorted by path, code unit): a directory joins the open run unless the run is non-empty and adding it would exceed targetTokens.

<a id="interface-readDirectoryViewTexts"></a>

**`readDirectoryViewTexts`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:95-108` · function · ×2 files · ×5 uses

```ts
export async function readDirectoryViewTexts(
  repositoryDir: string,
  directories: readonly string[],
): Promise<Map<string, string>>
```

The view text of each of `directories` as the map is now: path -> text.

<a id="interface-SizedDirectory"></a>

**`SizedDirectory`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:19-22` · interface · ×1 files · ×1 uses

```ts
export interface SizedDirectory
```

A directory of the map with the estimated tokens of its view text; path "" = the root.

<a id="interface-parentOf"></a>

**`parentOf`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:30-33` · function · ×1 files · ×1 uses

```ts
export function parentOf(path: string): string
```

The directory holding `path`; the root "" for a top-level path.
