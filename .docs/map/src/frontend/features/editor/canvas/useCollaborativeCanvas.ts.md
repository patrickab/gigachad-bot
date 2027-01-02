# `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`

Keeps one canvas in sync with the server, so several clients can edit it at the same time.

It loads a snapshot, then sends local edits as small per-entity changes and applies the server's ordered stream of accepted changes. Local edits show at once as an overlay on the server's state. The canvas editor, the annotated PDF viewer and the phone's read-only viewer of stored canvases get their document from here.

Consumes:
- The canvas API: a snapshot with its revision, a submit call and a stream of accepted batches that can ask for a resync
- The browser's online state, to tell offline from error and to reload a failed snapshot

Provides:
- The current document, a replace function, a sync status, why the latest failed load or send failed, and a manual retry
- Edits not yet sent when the canvas closes are still sent in order while the page stays; network errors and 408, 429 or 5xx answers are retried, up to the attempt limit while the canvas is open and without limit once closed
- On a resync, a reload of the snapshot with unsent edits kept on top

Invariants:
- After a loaded snapshot, the stream is the only source of server content until the next reload; a submit response only names the revision that holds the batch
- Remote content is rendered synchronously (flushSync): an edit diffed against the older rendered document would delete or revert it
- An in-flight batch acknowledged at or below a reloaded snapshot's revision is cleared, since the stream will not repeat it
- Only one submit is in flight at a time, per session
- `closeStream` is set exactly while a stream follows: retry and the online signal reload the snapshot when it is not
- The send retry and the snapshot reload use separate timers, so an edit cannot cancel a pending reload
- The endpoint must compare equal between renders: a different one starts a new session and blanks the document
- Late callbacks of an earlier session must not publish

State:
- One session object per endpoint in a ref: server document, revision, pending and in-flight changes, retry count

Facts:
- `failureMessage` is not cleared when a later attempt succeeds, so it says something only together with the status or a missing document
- Edits still queued when the page goes away, or refused by the server with another error, are lost; a closed canvas has nobody to tell
- The viewport is kept locally and never sent
- Resending is safe while the server's log holds the mutation id (30 days)
- Pending changes are compacted to the latest per entity, and an upsert carries the whole entity
- An edit made before the snapshot has loaded is ignored
- The canvas stream in `lib/client` drops replayed batches and reconnects by itself, and the hook relies on both

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/mobile/canvas/useCanvasDocument.ts`](../../mobile/canvas/useCanvasDocument.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCollaborativeCanvas`](#interface-useCollaborativeCanvas) | function | ×3 | ×3 |  | `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:72-243` |
| [`CollaborativeCanvas`](#interface-CollaborativeCanvas) | interface | ×0 | ×0 |  | `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:18-26` |

<a id="interface-useCollaborativeCanvas"></a>

**`useCollaborativeCanvas`** · `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:72-243` · function · ×3 files · ×3 uses

```ts
export function useCollaborativeCanvas(endpoint: CanvasEndpoint): CollaborativeCanvas
```

<a id="interface-CollaborativeCanvas"></a>

**`CollaborativeCanvas`** · `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:18-26` · interface · ×0 files · ×0 uses

```ts
export interface CollaborativeCanvas
```
