# `packages/memory-store/ts/repo_map/scouting/directory-views.ts`

Prepares what a scout that writes or checks overviews is shown of each directory, and estimates its size.

Consumes:
- The repository snapshot and map views

Provides:
- One text per directory: its rendered full map view plus the imports among its own files and inside it, those files' note descriptions and lists, and its subdirectories' overview descriptions
- A token estimate of such a text, by which the passes group directories

Facts:
- The directory's imports from and imported by other directories come from the full view's rendering, not from this file
- Token figures are an estimate (characters / 4), not a tokenizer count
- A path that is not a directory of the map throws

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](../notes/render.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](../populate/overview-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`depthOf`](#interface-depthOf) | function | ×2 | ×5 |  | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:18-20` |
| [`estimatedTokens`](#interface-estimatedTokens) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:75-77` |
| [`readDirectoryViewTexts`](#interface-readDirectoryViewTexts) | function | ×2 | ×5 | Maps each directory to its view text. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:60-73` |
| [`SizedDirectory`](#interface-SizedDirectory) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:12-16` |

<a id="interface-depthOf"></a>

**`depthOf`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:18-20` · function · ×2 files · ×5 uses

```ts
export function depthOf(directoryPath: string): number
```

<a id="interface-estimatedTokens"></a>

**`estimatedTokens`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:75-77` · function · ×2 files · ×2 uses

```ts
export function estimatedTokens(text: string): number
```

<a id="interface-readDirectoryViewTexts"></a>

**`readDirectoryViewTexts`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:60-73` · function · ×2 files · ×5 uses

```ts
export async function readDirectoryViewTexts(
  repositoryDir: string,
  directories: readonly string[],
): Promise<Map<string, string>>
```

Maps each directory to its view text.

<a id="interface-SizedDirectory"></a>

**`SizedDirectory`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:12-16` · interface · ×1 files · ×1 uses

```ts
export interface SizedDirectory
```
