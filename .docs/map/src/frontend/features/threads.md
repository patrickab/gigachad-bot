# `src/frontend/features/threads`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`SecretRequestCard.tsx`](threads/SecretRequestCard.tsx.md)       | One open secret request of an agent thread, answered with a reference (contract thread-view, "Secret requests"). |
| [`liveThread.ts`](threads/liveThread.ts.md)                       | One agent thread's live state on the shared socket (`threadSocket.ts`): summary, transcript, context usage, connection. |
| [`renderers.ts`](threads/renderers.ts.md)                         | The thread view's extension points for harness items (contract thread-view-docked): native React UI for a… |
| [`threadLists.ts`](threads/threadLists.ts.md)                     | The user's thread lists and the harness catalog, shared by every view through `lib/resource`. |
| [`threadSessions.ts`](threads/threadSessions.ts.md)               | The rows of the Pi session lists (sidebar, session picker, workspace picker, tab dots, notifications): the user's… |
| [`threadSocket.ts`](threads/threadSocket.ts.md)                   | The page's one WebSocket for agent threads (`WS /api/threads/ws`, contract threads-http-api), shared by every watched… |
| [`threadUsage.ts`](threads/threadUsage.ts.md)                     | Usage readouts (contract thread-view "Usage"): a thread's token sums and every harness's quota meters. |
| [`transcript.ts`](threads/transcript.ts.md)                       | Pure mapping of the engine's transcript items and events onto `ThreadItem`s (contract thread-view, "Mapping engine… |
| [`types.ts`](threads/types.ts.md)                                 | The engine-neutral thread model every agent view renders (contract thread-view): features import thread types from… |
| [`useResource.ts`](threads/useResource.ts.md)                     | Subscribes a component to a `lib/resource` value and loads it while mounted. |
| [`useThread.ts`](threads/useThread.ts.md)                         | A view's hold on one agent thread: its live summary and transcript (`liveThread.ts`) plus the actions the user takes on… |
| [`useThreadFollowUps.ts`](threads/useThreadFollowUps.ts.md)       | Follow-ups held while an agent thread runs (contract pi-tab-threads, "Queued (follow-up) messages"): the browser holds… |
| [`useThreadReviewTarget.ts`](threads/useThreadReviewTarget.ts.md) | A diff review's delivery to an agent thread: the candidates are the user's threads working in the diff's folder or… |
| [`useThreadSecrets.ts`](threads/useThreadSecrets.ts.md)           | The open secret requests of one agent thread (contract thread-view, "Secret requests"), for `SecretRequestCard`. |
| [`useThreadShell.ts`](threads/useThreadShell.ts.md)               | A thread's `!`/`!!` shell commands (contract pi-tab-threads, "Shell commands"): run in the thread's folder by the… |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/backend/`](../lib/backend.md)
- [`src/frontend/lib/backend/api/`](../lib/backend/api.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadItem`](../lib/domain/threads.ts.md#interface-ThreadItem) | re-export | ×8 | ×41 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`Transcript`](threads/types.ts.md#interface-Transcript) | interface | ×8 | ×15 |  | `src/frontend/features/threads/types.ts:14-21` |
| [`useThreadSelector`](threads/useThread.ts.md#interface-useThreadSelector) | function | ×7 | ×18 | Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes… | `src/frontend/features/threads/useThread.ts:54-59` |
| [`ThreadSummary`](../lib/domain/threads.ts.md#interface-ThreadSummary) | re-export | ×5 | ×8 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`LiveThreadState`](threads/liveThread.ts.md#interface-LiveThreadState) | interface | ×4 | ×13 |  | `src/frontend/features/threads/liveThread.ts:22-31` |
| [`liveThread`](threads/liveThread.ts.md#interface-liveThread) | function | ×4 | ×4 | The thread's live state, shared by every view of it. | `src/frontend/features/threads/liveThread.ts:49-56` |
| [`HarnessItem`](threads/renderers.ts.md#interface-HarnessItem) | type | ×3 | ×4 |  | `src/frontend/features/threads/renderers.ts:10` |
| [`SessionRow`](threads/threadSessions.ts.md#interface-SessionRow) | type | ×3 | ×23 | One row of a session list: a thread, or an interactive session file that opens by importing it. | `src/frontend/features/threads/threadSessions.ts:44-46` |
| [`registerItemRenderer`](threads/renderers.ts.md#interface-registerItemRenderer) | function | ×3 | ×3 | Render harness items matching `match` with `render`, ahead of every earlier registration. | `src/frontend/features/threads/renderers.ts:30-32` |
| [`threadOfRow`](threads/threadSessions.ts.md#interface-threadOfRow) | function | ×3 | ×3 | The thread of `row`: a thread row's own, an importable file imported now (registered to the user). | `src/frontend/features/threads/threadSessions.ts:295-300` |
| [`useSessionRows`](threads/threadSessions.ts.md#interface-useSessionRows) | function | ×3 | ×3 | The merged rows of `filter`, newest first, kept live. | `src/frontend/features/threads/threadSessions.ts:256-260` |
| [`useThreadActions`](threads/useThread.ts.md#interface-useThreadActions) | function | ×3 | ×3 | The actions on `threadId`, stable for the thread. | `src/frontend/features/threads/useThread.ts:62-65` |
| [`CheckpointId`](../lib/domain/threads.ts.md#interface-CheckpointId) | re-export | ×2 | ×4 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`Harness`](../lib/domain/threads.ts.md#interface-Harness) | re-export | ×2 | ×7 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`ModelRef`](../lib/domain/threads.ts.md#interface-ModelRef) | re-export | ×2 | ×8 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`OutgoingImage`](../lib/domain/threads.ts.md#interface-OutgoingImage) | re-export | ×2 | ×4 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`SessionStatus`](threads/threadSessions.ts.md#interface-SessionStatus) | interface | ×2 | ×6 | What a row's dot shows. | `src/frontend/features/threads/threadSessions.ts:54-61` |
| [`ThreadImage`](../lib/domain/threads.ts.md#interface-ThreadImage) | re-export | ×2 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`ThreadStatus`](../lib/domain/threads.ts.md#interface-ThreadStatus) | re-export | ×2 | ×4 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`createThread`](threads/threadLists.ts.md#interface-createThread) | function | ×2 | ×2 | Start a thread, registered to the current user. | `src/frontend/features/threads/threadLists.ts:47-51` |
| [`markThreadRead`](threads/threadSessions.ts.md#interface-markThreadRead) | function | ×2 | ×2 | Clear the unread mark of `threadId`, e.g. while it is in view. | `src/frontend/features/threads/threadSessions.ts:165-169` |
| [`useSessionStatuses`](threads/threadSessions.ts.md#interface-useSessionStatuses) | function | ×2 | ×2 | The dot of every row in `rows`, keyed by row key. | `src/frontend/features/threads/threadSessions.ts:271-274` |
| [`ContextUsage`](../lib/domain/threads.ts.md#interface-ContextUsage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`Dialog`](threads/types.ts.md#interface-Dialog) | type | ×1 | ×1 | An open request for the user's answer: a secret request or an extension dialog (select, confirm, input). | `src/frontend/features/threads/types.ts:12` |
| [`Json`](../lib/domain/threads.ts.md#interface-Json) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`Model`](../lib/domain/threads.ts.md#interface-Model) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`SecretRequestCard`](threads/SecretRequestCard.tsx.md#interface-SecretRequestCard) | function | ×1 | ×1 |  | `src/frontend/features/threads/SecretRequestCard.tsx:21-79` |
| [`SendMode`](../lib/domain/threads.ts.md#interface-SendMode) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`SessionNode`](threads/threadSessions.ts.md#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/features/threads/threadSessions.ts:48-51` |
| [`ThreadActions`](threads/useThread.ts.md#interface-ThreadActions) | interface | ×1 | ×1 |  | `src/frontend/features/threads/useThread.ts:15-29` |
| [`ThreadCommand`](../lib/domain/threads.ts.md#interface-ThreadCommand) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`UiPartItem`](threads/renderers.ts.md#interface-UiPartItem) | type | ×1 | ×1 |  | `src/frontend/features/threads/renderers.ts:11` |
| [`archiveSessionRow`](threads/threadSessions.ts.md#interface-archiveSessionRow) | function | ×1 | ×1 |  | `src/frontend/features/threads/threadSessions.ts:327-332` |
| [`deleteSessionRow`](threads/threadSessions.ts.md#interface-deleteSessionRow) | function | ×1 | ×1 | Delete `row`'s thread; an importable file is imported first, so it leaves the lists while the file stays on disk. | `src/frontend/features/threads/threadSessions.ts:335-340` |
| [`loadThreadState`](threads/transcript.ts.md#interface-loadThreadState) | function | ×1 | ×1 | The state of a transcript read whole (`GET /items`, `GET /checkpoints`), before any event, behind an imported thread's… | `src/frontend/features/threads/transcript.ts:36-45` |
| [`observeSessionThreads`](threads/threadSessions.ts.md#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/features/threads/threadSessions.ts:277-290` |
| [`pinSessionRow`](threads/threadSessions.ts.md#interface-pinSessionRow) | function | ×1 | ×1 |  | `src/frontend/features/threads/threadSessions.ts:321-325` |
| [`readSessionTranscript`](threads/threadSessions.ts.md#interface-readSessionTranscript) | function | ×1 | ×1 | The whole transcript of `row`: a thread's (an imported one's history before it), or a file's read-only. | `src/frontend/features/threads/threadSessions.ts:343-354` |
| [`registerUiPartRenderer`](threads/renderers.ts.md#interface-registerUiPartRenderer) | function | ×1 | ×1 | Render UI-only parts of `tool` with `render`, in place of an earlier registration of that tool. | `src/frontend/features/threads/renderers.ts:41-43` |
| [`renderHarnessItem`](threads/renderers.ts.md#interface-renderHarnessItem) | function | ×1 | ×1 | `item` through the last renderer matching it, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/threads/renderers.ts:35-38` |
| [`renderUiPart`](threads/renderers.ts.md#interface-renderUiPart) | function | ×1 | ×1 | `part` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/threads/renderers.ts:46-49` |
| [`searchSessionThreads`](threads/threadSessions.ts.md#interface-searchSessionThreads) | function | ×1 | ×1 | Threads whose transcripts match `query`, none for a blank query. | `src/frontend/features/threads/threadSessions.ts:357-360` |
| [`sessionForest`](threads/threadSessions.ts.md#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/features/threads/threadSessions.ts:97-108` |
| [`threadOfSession`](threads/threadSessions.ts.md#interface-threadOfSession) | function | ×1 | ×2 | The thread of Pi session `sessionId`: a listed thread with that id or imported from that file, else the interactive… | `src/frontend/features/threads/threadSessions.ts:306-319` |
| [`useHarnessCatalog`](threads/threadLists.ts.md#interface-useHarnessCatalog) | function | ×1 | ×1 | The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`). | `src/frontend/features/threads/threadLists.ts:41-44` |
| [`useHarnesses`](threads/threadLists.ts.md#interface-useHarnesses) | function | ×1 | ×1 | Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/features/threads/threadLists.ts:36-38` |
| [`useResource`](threads/useResource.ts.md#interface-useResource) | function | ×1 | ×1 | `resource`'s value while mounted, loaded on mount; `error` is the first load's failure. | `src/frontend/features/threads/useResource.ts:10-22` |
| [`useThread`](threads/useThread.ts.md#interface-useThread) | function | ×1 | ×1 | Hold `threadId` live while mounted. `summary` is null until the first read answers. Re-renders on every change of the… | `src/frontend/features/threads/useThread.ts:70-82` |
| [`useThreadFollowUps`](threads/useThreadFollowUps.ts.md#interface-useThreadFollowUps) | function | ×1 | ×1 | The thread's held follow-ups for `ThreadView`, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:106-111` |
| [`useThreadSecrets`](threads/useThreadSecrets.ts.md#interface-useThreadSecrets) | function | ×1 | ×1 |  | `src/frontend/features/threads/useThreadSecrets.ts:22-75` |
| [`useThreadSessionStatus`](threads/threadSessions.ts.md#interface-useThreadSessionStatus) | function | ×1 | ×2 | The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed. | `src/frontend/features/threads/threadSessions.ts:263-268` |
| [`useThreadShell`](threads/useThreadShell.ts.md#interface-useThreadShell) | function | ×1 | ×1 | Run `command` in `threadId`'s folder; rejects with the route's message when the run is refused. | `src/frontend/features/threads/useThreadShell.ts:9-13` |
| [`useThreadUsage`](threads/threadUsage.ts.md#interface-useThreadUsage) | function | ×1 | ×1 | The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while… | `src/frontend/features/threads/threadUsage.ts:23-37` |

**`ThreadItem`** · `src/frontend/features/threads/types.ts:7` · re-export · ×8 files · ×41 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-ThreadItem)

**`Transcript`** · `src/frontend/features/threads/types.ts:14-21` · interface · ×8 files · ×15 uses

```ts
export interface Transcript
```

**`useThreadSelector`** · `src/frontend/features/threads/useThread.ts:54-59` · function · ×7 files · ×18 uses

```ts
export function useThreadSelector<T>(threadId: string, select: (state: LiveThreadState) => T): T
```

Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes (`Object.is`).

`select` must answer the same value for an unchanged state: a field of it, or a primitive derived from it, never a new object.

**`ThreadSummary`** · `src/frontend/features/threads/types.ts:7` · re-export · ×5 files · ×8 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-ThreadSummary)

**`LiveThreadState`** · `src/frontend/features/threads/liveThread.ts:22-31` · interface · ×4 files · ×13 uses

```ts
export interface LiveThreadState
```

**`liveThread`** · `src/frontend/features/threads/liveThread.ts:49-56` · function · ×4 files · ×4 uses

```ts
export function liveThread(threadId: string): LiveThread
```

The thread's live state, shared by every view of it.

**`HarnessItem`** · `src/frontend/features/threads/renderers.ts:10` · type · ×3 files · ×4 uses

```ts
export type HarnessItem
```

**`SessionRow`** · `src/frontend/features/threads/threadSessions.ts:44-46` · type · ×3 files · ×23 uses

```ts
export type SessionRow
```

One row of a session list: a thread, or an interactive session file that opens by importing it.

**`registerItemRenderer`** · `src/frontend/features/threads/renderers.ts:30-32` · function · ×3 files · ×3 uses

```ts
export function registerItemRenderer(match: ItemMatch, render: ItemRenderer): void
```

Render harness items matching `match` with `render`, ahead of every earlier registration.

**`threadOfRow`** · `src/frontend/features/threads/threadSessions.ts:295-300` · function · ×3 files · ×3 uses

```ts
export async function threadOfRow(row: SessionRow): Promise<ThreadSummary>
```

The thread of `row`: a thread row's own, an importable file imported now (registered to the user).

**`useSessionRows`** · `src/frontend/features/threads/threadSessions.ts:256-260` · function · ×3 files · ×3 uses

```ts
export function useSessionRows(filter: ThreadListFilter = {}): { rows: SessionRow[]; loading: boolean; error: string | null }
```

The merged rows of `filter`, newest first, kept live.

**`useThreadActions`** · `src/frontend/features/threads/useThread.ts:62-65` · function · ×3 files · ×3 uses

```ts
export function useThreadActions(threadId: string): ThreadActions
```

The actions on `threadId`, stable for the thread.

**`CheckpointId`** · `src/frontend/features/threads/types.ts:6` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-CheckpointId)

**`Harness`** · `src/frontend/features/threads/types.ts:6` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-Harness)

**`ModelRef`** · `src/frontend/features/threads/types.ts:6` · re-export · ×2 files · ×8 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-ModelRef)

**`OutgoingImage`** · `src/frontend/features/threads/types.ts:6` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-OutgoingImage)

**`SessionStatus`** · `src/frontend/features/threads/threadSessions.ts:54-61` · interface · ×2 files · ×6 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

**`ThreadImage`** · `src/frontend/features/threads/types.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-ThreadImage)

**`ThreadStatus`** · `src/frontend/features/threads/types.ts:7` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-ThreadStatus)

**`createThread`** · `src/frontend/features/threads/threadLists.ts:47-51` · function · ×2 files · ×2 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

**`markThreadRead`** · `src/frontend/features/threads/threadSessions.ts:165-169` · function · ×2 files · ×2 uses

```ts
export function markThreadRead(threadId: string): void
```

Clear the unread mark of `threadId`, e.g. while it is in view.

**`useSessionStatuses`** · `src/frontend/features/threads/threadSessions.ts:271-274` · function · ×2 files · ×2 uses

```ts
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus>
```

The dot of every row in `rows`, keyed by row key.

**`ContextUsage`** · `src/frontend/features/threads/types.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-ContextUsage)

**`Dialog`** · `src/frontend/features/threads/types.ts:12` · type · ×1 files · ×1 uses

```ts
export type Dialog
```

An open request for the user's answer: a secret request or an extension dialog (select, confirm, input).

**`Json`** · `src/frontend/features/threads/types.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-Json)

**`Model`** · `src/frontend/features/threads/types.ts:6` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-Model)

**`SecretRequestCard`** · `src/frontend/features/threads/SecretRequestCard.tsx:21-79` · function · ×1 files · ×1 uses

```tsx
export function SecretRequestCard({ request, onAnswer, onDecline }: {
  request: OpenSecretRequest
  onAnswer: (answer: string) => Promise<void>
  onDecline: () => Promise<void>
})
```

**`SendMode`** · `src/frontend/features/threads/types.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-SendMode)

**`SessionNode`** · `src/frontend/features/threads/threadSessions.ts:48-51` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

**`ThreadActions`** · `src/frontend/features/threads/useThread.ts:15-29` · interface · ×1 files · ×1 uses

```ts
export interface ThreadActions
```

**`ThreadCommand`** · `src/frontend/features/threads/types.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../lib/domain/threads.ts.md#interface-ThreadCommand)

**`UiPartItem`** · `src/frontend/features/threads/renderers.ts:11` · type · ×1 files · ×1 uses

```ts
export type UiPartItem
```

**`archiveSessionRow`** · `src/frontend/features/threads/threadSessions.ts:327-332` · function · ×1 files · ×1 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

**`deleteSessionRow`** · `src/frontend/features/threads/threadSessions.ts:335-340` · function · ×1 files · ×1 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

Delete `row`'s thread; an importable file is imported first, so it leaves the lists while the file stays on disk.

**`loadThreadState`** · `src/frontend/features/threads/transcript.ts:36-45` · function · ×1 files · ×1 uses

```ts
export function loadThreadState(
  threadId: string, items: TranscriptItem[], status: ThreadStatus, checkpoints: Checkpoint[] = [], history: ThreadItem[] = [],
): ThreadState
```

The state of a transcript read whole (`GET /items`, `GET /checkpoints`), before any event, behind an imported thread's `history`.

**`observeSessionThreads`** · `src/frontend/features/threads/threadSessions.ts:277-290` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

**`pinSessionRow`** · `src/frontend/features/threads/threadSessions.ts:321-325` · function · ×1 files · ×1 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

**`readSessionTranscript`** · `src/frontend/features/threads/threadSessions.ts:343-354` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow): Promise<Transcript>
```

The whole transcript of `row`: a thread's (an imported one's history before it), or a file's read-only.

**`registerUiPartRenderer`** · `src/frontend/features/threads/renderers.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function registerUiPartRenderer(tool: string, render: UiPartRenderer): void
```

Render UI-only parts of `tool` with `render`, in place of an earlier registration of that tool.

**`renderHarnessItem`** · `src/frontend/features/threads/renderers.ts:35-38` · function · ×1 files · ×1 uses

```ts
export function renderHarnessItem(item: HarnessItem, fallback: () => ReactNode): ReactNode
```

`item` through the last renderer matching it, which gets `fallback` as `next`; `fallback()` without one.

**`renderUiPart`** · `src/frontend/features/threads/renderers.ts:46-49` · function · ×1 files · ×1 uses

```ts
export function renderUiPart(part: UiPartItem, fallback: () => ReactNode): ReactNode
```

`part` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one.

**`searchSessionThreads`** · `src/frontend/features/threads/threadSessions.ts:357-360` · function · ×1 files · ×1 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a blank query.

**`sessionForest`** · `src/frontend/features/threads/threadSessions.ts:97-108` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

**`threadOfSession`** · `src/frontend/features/threads/threadSessions.ts:306-319` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The thread of Pi session `sessionId`: a listed thread with that id or imported from that file, else the interactive file
imported now. Null when no interactive file has the id (a factory agent's session, contract legacy-session-transcript).

**`useHarnessCatalog`** · `src/frontend/features/threads/threadLists.ts:41-44` · function · ×1 files · ×1 uses

```ts
export function useHarnessCatalog(): { harnesses: Harness[]; error: string | null; isSettled: boolean }
```

The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`).

**`useHarnesses`** · `src/frontend/features/threads/threadLists.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function useHarnesses(): Harness[]
```

Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls.

**`useResource`** · `src/frontend/features/threads/useResource.ts:10-22` · function · ×1 files · ×1 uses

```ts
export function useResource<T>(resource: Resource<T>): { value: T | undefined; error: string | null }
```

`resource`'s value while mounted, loaded on mount; `error` is the first load's failure.

**`useThread`** · `src/frontend/features/threads/useThread.ts:70-82` · function · ×1 files · ×1 uses

```ts
export function useThread(threadId: string)
```

Hold `threadId` live while mounted. `summary` is null until the first read answers. Re-renders on every change of the thread.

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:106-111` · function · ×1 files · ×1 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups for `ThreadView`, shared by every view of the thread.

**`useThreadSecrets`** · `src/frontend/features/threads/useThreadSecrets.ts:22-75` · function · ×1 files · ×1 uses

```ts
export function useThreadSecrets(threadId: ThreadId): ThreadSecrets
```

**`useThreadSessionStatus`** · `src/frontend/features/threads/threadSessions.ts:263-268` · function · ×1 files · ×2 uses

```ts
export function useThreadSessionStatus(threadId: string | null): SessionStatus
```

The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed.

**`useThreadShell`** · `src/frontend/features/threads/useThreadShell.ts:9-13` · function · ×1 files · ×1 uses

```ts
export function useThreadShell(threadId: string): (command: string, context: boolean) => Promise<void>
```

Run `command` in `threadId`'s folder; rejects with the route's message when the run is refused.

**`useThreadUsage`** · `src/frontend/features/threads/threadUsage.ts:23-37` · function · ×1 files · ×1 uses

```ts
export function useThreadUsage(
  threadId: string,
): { usage: ThreadUsage | null; cacheHitRate: number | null; error: string | null }
```

The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while mounted.
