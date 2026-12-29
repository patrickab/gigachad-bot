# `packages/memory-store/ts/repo_map/usage.ts`

Answers who uses a file, computed from the code of the working tree or a commit: its importers, the users of each name…

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/index.ts`](analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/interfaces.ts`](notes/interfaces.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](paths.ts.md)
- [`packages/memory-store/ts/repo_map/test-setups.ts`](test-setups.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ExportUsage`](#interface-ExportUsage) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/usage.ts:12-19` |
| [`FileUsage`](#interface-FileUsage) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/usage.ts:21-33` |
| [`readFileUsages`](#interface-readFileUsages) | function | ×1 | ×0 | The usage of those `paths` that are files of the import graph (`readGraphFiles`), test files included; another path has… | `packages/memory-store/ts/repo_map/usage.ts:45-77` |

<a id="interface-ExportUsage"></a>

**`ExportUsage`** · `packages/memory-store/ts/repo_map/usage.ts:12-19` · interface · ×2 files · ×1 uses

```ts
export interface ExportUsage
```

<a id="interface-FileUsage"></a>

**`FileUsage`** · `packages/memory-store/ts/repo_map/usage.ts:21-33` · interface · ×2 files · ×2 uses

```ts
export interface FileUsage
```

<a id="interface-readFileUsages"></a>

**`readFileUsages`** · `packages/memory-store/ts/repo_map/usage.ts:45-77` · function · ×1 files · ×0 uses

```ts
export async function readFileUsages(
  repositoryDir: string,
  paths: readonly string[],
  options: NotesReadOptions = {},
): Promise<Map<string, FileUsage>>
```

The usage of those `paths` that are files of the import graph (`readGraphFiles`), test files included; another path has no entry.
