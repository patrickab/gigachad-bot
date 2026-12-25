# `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`

Keeps one canvas in sync with the server, so several clients can edit it at the same time.

It loads a snapshot, then sends local edits as small per-entity changes and applies the server's ordered stream of accepted changes. Local edits show at once as an overlay on the server's state. Every editor of a stored, nested file-backed or shared canvas gets its document from here; the phone's read-only viewer loads its own.

Consumes:
- The canvas API: a snapshot with its revision, a submit call and a gapless stream of accepted batches
- The browser's online state, to tell offline from error and to reload a failed snapshot

Provides:
- The current document, a replace function, a sync status and a manual retry
- Edits not yet sent when the canvas closes or changes are still sent in order, behind a submit that is in flight; network errors and 408, 429 or 5xx answers are retried up to the attempt limit

Invariants:
- After the loaded snapshot, the stream is the only source of server content; a submit response only names the revision that holds the batch
- A stream batch is rendered synchronously (flushSync): an edit diffed against the older rendered document would delete or revert what the batch changed
- While the canvas is open, sent changes stay as an overlay until the stream delivers their revision, otherwise they would flicker away; a closed session has no stream, so there the submit response clears them
- Only one submit is in flight at a time, per session
- The endpoint must compare equal between renders: a different one starts a new session and blanks the document
- Late callbacks of an earlier session must not publish: they are told apart by comparing the session or its endpoint

State:
- One session object per endpoint in a ref: server document, revision, pending and in-flight changes, retry count; a closed session lives on only in its running submit or retry timer

Facts:
- Edits queued at closing are lost when the page itself goes away, when the retries run out (about eight seconds of failures) or when the server refuses the batch; nobody is told
- The viewport is kept locally and never sent
- Resending is safe because the server recognises mutation ids
- Only network errors and 408, 429 or 5xx answers are retried, at most five times with backoff; in an open canvas other API errors keep the edits pending until the next edit, a manual retry or the stream's return from offline
- Pending changes are compacted to the latest per entity, and an upsert carries the whole entity
- An edit made before the snapshot has loaded is ignored

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCollaborativeCanvas`](#interface-useCollaborativeCanvas) | function | ×2 | ×2 | Server-sequenced collaboration for one `.canvas` document. POSTs only acknowledge the revision holding a batch; the… | `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:78-235` |
| [`CollaborativeCanvas`](#interface-CollaborativeCanvas) | interface | ×0 | ×0 |  | `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:23-29` |

<a id="interface-useCollaborativeCanvas"></a>

**`useCollaborativeCanvas`** · `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:78-235` · function · ×2 files · ×2 uses

```ts
export function useCollaborativeCanvas(endpoint: CanvasEndpoint): CollaborativeCanvas
```

Server-sequenced collaboration for one `.canvas` document. POSTs only acknowledge
the revision holding a batch; the gapless stream is the single source of content.

<a id="interface-CollaborativeCanvas"></a>

**`CollaborativeCanvas`** · `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:23-29` · interface · ×0 files · ×0 uses

```ts
export interface CollaborativeCanvas
```
