# `src/frontend/features/editor/architecture/useArchitectureView.ts`

Loads a project's architecture for one window and saves its edits to the server, one at a time in order.

Every window of a project shows the same shared workspace (all its `.c4` files, parsed). This hook looks up the view the server names for a file, shows an edited graph immediately, and replaces it with the server's answer.

Consumes:
- The shared architecture resource per project
- The change stream that reports edits from other devices to an architecture stored in the database
- The file watch on the folder the workspace answer names, for an architecture kept on disk (an agent, git or another device changed it)
- The server's validation of each write against the model as it is then; a refusal carries the reason

Provides:
- The graph to draw: the server's view, local drafts and any edit still in flight, with frames grown around children outside them
- A write queue that the window's file tree and text editor use too, so the writes of a project's architecture windows stay ordered; a source saved elsewhere, such as in the document editor, bypasses it
- One error line for the window: a refused edit, or else a failed load
- A change in the watched folder also announces the window's file as `graph/<slug>/<file>`, so an open editor of its source text reads it again

Invariants:
- Writes sent through this hook run one after another per project, across all its architecture windows on the page
- The optimistic graph is cleared when this window's queue is empty or the window shows another view, so an earlier answer never wipes a later edit of the same view
- Drafts and the optimistic graph are dropped when the view changes, the view being identified by project and view id; files that open in one view keep them
- The optimistic graph is drawn instead of the server's view and the drafts, so an edit without operations has to update it too while it is set, or a new draft stays invisible until the write ends
- An edit is compared with the graph the user saw, so a frame's automatic growth itself is not saved as a change

State:
- The write queues, one per project, at module level
- Untitled drafts and the optimistic graph per window, both belonging to the view shown

Facts:
- The first time an editable view without saved positions is drawn, an empty layout operation is sent, which saves LikeC4's layout so later edits do not move what the user has seen
- That operation is not sent for a view whose saved layout file cannot be read, which leaves the file alone
- A change during a write, from another device or on disk, invalidates the answer, which may predate it
- Going back to a view before its write is answered shows the server's view without that edit until the answer arrives
- The window's own writes to a folder are reported by its watch too, so each is followed by one more read
- The folder reports itself once its watch begins, which covers what changed while no window showed it
- The text is stored under a logical key that no disk change reports, hence the announcement
- Queued writes are lost when the page is closed or reloaded before they were sent

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../../hooks/useFollowFiles.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../../hooks/useResetOnChange.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Mutate`](#interface-Mutate) | type | ×1 | ×1 |  | `src/frontend/features/editor/architecture/useArchitectureView.ts:11` |
| [`useArchitectureView`](#interface-useArchitectureView) | function | ×1 | ×1 | A `.c4` file of a project's architecture with the view it opens in and that view's graph; a module opens its system's… | `src/frontend/features/editor/architecture/useArchitectureView.ts:18-131` |

<a id="interface-Mutate"></a>

**`Mutate`** · `src/frontend/features/editor/architecture/useArchitectureView.ts:11` · type · ×1 files · ×1 uses

```ts
export type Mutate
```

<a id="interface-useArchitectureView"></a>

**`useArchitectureView`** · `src/frontend/features/editor/architecture/useArchitectureView.ts:18-131` · function · ×1 files · ×1 uses

```ts
export function useArchitectureView(slug: string, file: string)
```

A `.c4` file of a project's architecture with the view it opens in and that view's graph; a module opens its system's view.
The project's writes, from all its windows, run one at a time. An edit shows at once, and `error` says why the server refused it.
