# `src/frontend/features/workbench/usePreparedWorkbench.ts`

Gets a file ready on disk before the workbench opens it, asking the backend only once per file.

Neovim and agents need a real file. A document that so far lives in the app's own storage is moved to disk by the backend first, and the tab is told its new path.

Consumes:
- The backend's prepare call, which answers the file's path on disk

Provides:
- A ready flag, the reason of a failure and a retry
- The new path when the document was moved

Invariants:
- A renamed file or another file of the same session counts as prepared and is not prepared again
- A stored document's entry stays until a mounted view has taken the move, so a move is not lost when its view went away

State:
- Prepare calls by path, in flight or done, in a module-level map

Facts:
- The shared map exists because effects run twice and views remount: a second call would ask to move the same document again
- A failed call is dropped from the map so that a retry asks again; after a taken move the old name is dropped so that a new document of that name is prepared on its own

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePreparedWorkbench`](#interface-usePreparedWorkbench) | function | ×1 | ×1 | Get the workbench item at `path` ready before it mounts: a stored document moves to disk, its new path goes to… | `src/frontend/features/workbench/usePreparedWorkbench.ts:39-76` |

<a id="interface-usePreparedWorkbench"></a>

**`usePreparedWorkbench`** · `src/frontend/features/workbench/usePreparedWorkbench.ts:39-76` · function · ×1 files · ×1 uses

```ts
export function usePreparedWorkbench(path: string, onMoved: (path: string) => void, sessionKey?: string)
```

Get the workbench item at `path` ready before it mounts: a stored document moves to disk, its new path goes to `onMoved`.

- `ready` is false until the backend answers
- The path `onMoved` hands back counts as prepared, so the item's new path does not prepare again
- A renamed file stays prepared: its item keeps the path it was opened under as `sessionKey`, and `path` is its current path
- Another file of the same session (`sessionKey`, a LaTeX project's buffer switch) stays prepared too, whatever path the session was prepared under
- `error` says why preparing `path` failed, `retry` asks again. Another path clears it
