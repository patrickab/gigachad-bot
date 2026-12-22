# `src/frontend/lib/client/state/transcript.ts`

Pure mapping of the engine's transcript items and events onto `ThreadItem`s (contract thread-view, "Mapping engine…

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](threadTypes.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](sessionRows.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadThreadState`](#interface-loadThreadState) | function | ×3 | ×3 | The state of a transcript read whole (`GET /items`, `GET /checkpoints`), before any event, behind an imported thread's… | `src/frontend/lib/client/state/transcript.ts:58-67` |
| [`applyThreadEvents`](#interface-applyThreadEvents) | function | ×1 | ×1 | `state` after `events`, in order. Returns `state` itself when `events` is empty. | `src/frontend/lib/client/state/transcript.ts:91-96` |
| [`emptyThreadState`](#interface-emptyThreadState) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/transcript.ts:41-55` |
| [`withCheckpoints`](#interface-withCheckpoints) | function | ×1 | ×1 | `state` with the thread's checkpoints replaced, every item's `checkpointId` set from them. | `src/frontend/lib/client/state/transcript.ts:70-74` |
| [`withToolStatusLines`](#interface-withToolStatusLines) | function | ×1 | ×2 | `state` with the thread's tool-server status lines replaced and merged into `statusLines`. | `src/frontend/lib/client/state/transcript.ts:84-88` |
| [`withUiParts`](#interface-withUiParts) | function | ×1 | ×3 | `state` with the thread's UI-only parts replaced and placed among its items. | `src/frontend/lib/client/state/transcript.ts:77-81` |

<a id="interface-loadThreadState"></a>

**`loadThreadState`** · `src/frontend/lib/client/state/transcript.ts:58-67` · function · ×3 files · ×3 uses

```ts
export function loadThreadState(
  threadId: string, items: TranscriptItem[], status: ThreadStatus, checkpoints: Checkpoint[] = [], history: ThreadItem[] = [],
): ThreadState
```

The state of a transcript read whole (`GET /items`, `GET /checkpoints`), before any event, behind an imported thread's `history`.

<a id="interface-applyThreadEvents"></a>

**`applyThreadEvents`** · `src/frontend/lib/client/state/transcript.ts:91-96` · function · ×1 files · ×1 uses

```ts
export function applyThreadEvents(state: ThreadState, threadId: string, events: readonly EngineEvent[]): ThreadState
```

`state` after `events`, in order. Returns `state` itself when `events` is empty.

<a id="interface-emptyThreadState"></a>

**`emptyThreadState`** · `src/frontend/lib/client/state/transcript.ts:41-55` · function · ×1 files · ×1 uses

```ts
export function emptyThreadState(status: ThreadStatus = "idle"): ThreadState
```

<a id="interface-withCheckpoints"></a>

**`withCheckpoints`** · `src/frontend/lib/client/state/transcript.ts:70-74` · function · ×1 files · ×1 uses

```ts
export function withCheckpoints(state: ThreadState, threadId: string, checkpoints: Checkpoint[]): ThreadState
```

`state` with the thread's checkpoints replaced, every item's `checkpointId` set from them.

<a id="interface-withToolStatusLines"></a>

**`withToolStatusLines`** · `src/frontend/lib/client/state/transcript.ts:84-88` · function · ×1 files · ×2 uses

```ts
export function withToolStatusLines(state: ThreadState, threadId: string, lines: ToolStatusLine[]): ThreadState
```

`state` with the thread's tool-server status lines replaced and merged into `statusLines`.

<a id="interface-withUiParts"></a>

**`withUiParts`** · `src/frontend/lib/client/state/transcript.ts:77-81` · function · ×1 files · ×3 uses

```ts
export function withUiParts(state: ThreadState, threadId: string, parts: UiPart[]): ThreadState
```

`state` with the thread's UI-only parts replaced and placed among its items.
