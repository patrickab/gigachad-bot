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
| [`depthOf`](#interface-depthOf) | function | ×2 | ×5 |  | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:17-19` |
| [`estimatedTokens`](#interface-estimatedTokens) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:95-97` |
| [`groupDirectories`](#interface-groupDirectories) | function | ×2 | ×2 | Groups consecutive directories up to `targetTokens`; a single larger one is a group of its own. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:100-116` |
| [`readDirectoryViewTexts`](#interface-readDirectoryViewTexts) | function | ×2 | ×5 | Maps each directory to its view text. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:80-93` |
| [`SizedDirectory`](#interface-SizedDirectory) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:11-15` |
| [`parentOf`](#interface-parentOf) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:21-24` |

<a id="interface-depthOf"></a>

**`depthOf`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:17-19` · function · ×2 files · ×5 uses

```ts
export function depthOf(directoryPath: string): number
```

<a id="interface-estimatedTokens"></a>

**`estimatedTokens`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:95-97` · function · ×2 files · ×2 uses

```ts
export function estimatedTokens(text: string): number
```

<a id="interface-groupDirectories"></a>

**`groupDirectories`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:100-116` · function · ×2 files · ×2 uses

```ts
export function groupDirectories(directories: readonly SizedDirectory[], targetTokens: number): SizedDirectory[][]
```

Groups consecutive directories up to `targetTokens`; a single larger one is a group of its own.

<a id="interface-readDirectoryViewTexts"></a>

**`readDirectoryViewTexts`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:80-93` · function · ×2 files · ×5 uses

```ts
export async function readDirectoryViewTexts(
  repositoryDir: string,
  directories: readonly string[],
): Promise<Map<string, string>>
```

Maps each directory to its view text.

<a id="interface-SizedDirectory"></a>

**`SizedDirectory`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:11-15` · interface · ×1 files · ×1 uses

```ts
export interface SizedDirectory
```

<a id="interface-parentOf"></a>

**`parentOf`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:21-24` · function · ×1 files · ×1 uses

```ts
export function parentOf(path: string): string
```
