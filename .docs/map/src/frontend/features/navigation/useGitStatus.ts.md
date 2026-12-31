# `src/frontend/features/navigation/useGitStatus.ts`

Tells the sidebar which files in mounted folders have uncommitted git changes, and which folders contain them.

Consumes:
- The backend's list of changed files per root (without line counts), with paths relative to that root
- The file watch's notices of a changed git checkout, and of checkouts the server does not watch

Provides:
- A lookup by absolute path: the change status of a file, `dirty` for a folder above a changed one, undefined when clean

Invariants:
- Marks keep their identity when a read finds nothing new, so unchanged reads cause no re-render
- A slower earlier read of a root never replaces a later one

State:
- The last read marks per root, in memory
- Which roots are unwatched or failed to read, for as long as the watch of one set of roots lasts

Facts:
- All roots are read when the hook starts, when the roots change and when the page shows again, a root alone when its checkout changes on disk, never on a timer
- The window regaining focus reads only the roots the server does not watch and those whose last read failed
- Nothing is read while the page is hidden
- A root that is no git repository or cannot be read has no marks and raises no error
- The root folder itself is never marked, only folders below it

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/navigation/useCodeMounts.ts`](useCodeMounts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useGitStatus`](#interface-useGitStatus) | function | ×1 | ×1 | The mark of a file or folder under the `roots` (absolute paths), undefined when clean. A folder holding changes is… | `src/frontend/features/navigation/useGitStatus.ts:31-68` |
| [`GitMark`](#interface-GitMark) | type | ×0 | ×0 |  | `src/frontend/features/navigation/useGitStatus.ts:9` |

<a id="interface-useGitStatus"></a>

**`useGitStatus`** · `src/frontend/features/navigation/useGitStatus.ts:31-68` · function · ×1 files · ×1 uses

```ts
export function useGitStatus(roots: readonly string[]): (path: string) => GitMark | undefined
```

The mark of a file or folder under the `roots` (absolute paths), undefined when clean. A folder holding changes is "dirty".

- Follows changes on disk while the page is visible
- The window's focus reads only the roots that the server does not watch or whose last read failed
- A root that is no git repository or cannot be read has no marks

<a id="interface-GitMark"></a>

**`GitMark`** · `src/frontend/features/navigation/useGitStatus.ts:9` · type · ×0 files · ×0 uses

```ts
export type GitMark
```
