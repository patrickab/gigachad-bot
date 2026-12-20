# `src/frontend/features/navigation/useGitStatus.ts`

Git marks of changed files and their folders under the mounted roots, read when the sidebar opens and on focus.

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/navigation/useCodeMounts.ts`](useCodeMounts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useGitStatus`](#interface-useGitStatus) | function | ×1 | ×1 | Git state of every changed file under the `roots` (absolute paths), and "dirty" for each folder above one. Reads when… | `src/frontend/features/navigation/useGitStatus.ts:18-48` |
| [`GitMark`](#interface-GitMark) | type | ×0 | ×0 |  | `src/frontend/features/navigation/useGitStatus.ts:8` |

<a id="interface-useGitStatus"></a>

**`useGitStatus`** · `src/frontend/features/navigation/useGitStatus.ts:18-48` · function · ×1 files · ×1 uses

```ts
export function useGitStatus(roots: readonly string[], active: boolean): (path: string) => GitMark | undefined
```

Git state of every changed file under the `roots` (absolute paths), and "dirty" for each folder above one.
Reads when `active` turns true (the sidebar opens) and when the window regains focus, not on a timer; a root that is no git repository or cannot be read has no marks.
Returns `markOf(path)`: the mark of a file or folder, undefined when clean.

<a id="interface-GitMark"></a>

**`GitMark`** · `src/frontend/features/navigation/useGitStatus.ts:8` · type · ×0 files · ×0 uses

```ts
export type GitMark
```
