# `src/frontend/features/threads/transcript.ts`

Pure mapping of the engine's transcript items and events onto `ThreadItem`s (contract thread-view, "Mapping engine…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/types.ts`](types.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadRoster.tsx`](../pi/useThreadRoster.tsx.md)
- [`src/frontend/features/threads/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](threadSessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadThreadState`](#interface-loadThreadState) | function | ×3 | ×3 | The state of a transcript read whole (`GET /items`, `GET /checkpoints`), before any event, behind an imported thread's… | `src/frontend/features/threads/transcript.ts:36-45` |
| [`applyThreadEvents`](#interface-applyThreadEvents) | function | ×1 | ×1 | `state` after `events`, in order. Returns `state` itself when `events` is empty. | `src/frontend/features/threads/transcript.ts:62-67` |
| [`emptyThreadState`](#interface-emptyThreadState) | function | ×1 | ×1 |  | `src/frontend/features/threads/transcript.ts:23-33` |
| [`withCheckpoints`](#interface-withCheckpoints) | function | ×1 | ×1 | `state` with the thread's checkpoints replaced, every item's `checkpointId` set from them. | `src/frontend/features/threads/transcript.ts:48-52` |
| [`withUiParts`](#interface-withUiParts) | function | ×1 | ×2 | `state` with the thread's UI-only parts replaced and placed among its items. | `src/frontend/features/threads/transcript.ts:55-59` |

<a id="interface-loadThreadState"></a>

**`loadThreadState`** · `src/frontend/features/threads/transcript.ts:36-45` · function · ×3 files · ×3 uses

```ts
export function loadThreadState(
  threadId: string, items: TranscriptItem[], status: ThreadStatus, checkpoints: Checkpoint[] = [], history: ThreadItem[] = [],
): ThreadState
```

The state of a transcript read whole (`GET /items`, `GET /checkpoints`), before any event, behind an imported thread's `history`.

<a id="interface-applyThreadEvents"></a>

**`applyThreadEvents`** · `src/frontend/features/threads/transcript.ts:62-67` · function · ×1 files · ×1 uses

```ts
export function applyThreadEvents(state: ThreadState, threadId: string, events: readonly EngineEvent[]): ThreadState
```

`state` after `events`, in order. Returns `state` itself when `events` is empty.

<a id="interface-emptyThreadState"></a>

**`emptyThreadState`** · `src/frontend/features/threads/transcript.ts:23-33` · function · ×1 files · ×1 uses

```ts
export function emptyThreadState(status: ThreadStatus = "idle"): ThreadState
```

<a id="interface-withCheckpoints"></a>

**`withCheckpoints`** · `src/frontend/features/threads/transcript.ts:48-52` · function · ×1 files · ×1 uses

```ts
export function withCheckpoints(state: ThreadState, threadId: string, checkpoints: Checkpoint[]): ThreadState
```

`state` with the thread's checkpoints replaced, every item's `checkpointId` set from them.

<a id="interface-withUiParts"></a>

**`withUiParts`** · `src/frontend/features/threads/transcript.ts:55-59` · function · ×1 files · ×2 uses

```ts
export function withUiParts(state: ThreadState, threadId: string, parts: UiPart[]): ThreadState
```

`state` with the thread's UI-only parts replaced and placed among its items.
