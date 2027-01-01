# `src/frontend/lib/client/state/transcript.ts`

Turns the agent engine's items and events into the transcript the thread views show.

Pure functions take a thread's state and a batch of new data and answer the next state. The live thread and the session lists both build on them.

Consumes:
- Engine items and events, checkpoints, UI-only tool output and tool-server status lines

Provides:
- The same items whether they were read whole, streamed or delivered twice, except the error notice of a failed turn, which its live event adds and no read brings back
- Text growth: an `item.appended` event replaces a known assistant or reasoning item's text from its offset on
- Tool calls merged with their results and nested calls, and items carrying their turn's checkpoint
- Unchanged items, and an unchanged item list, keep their identity, so views can memoize on them

Invariants:
- An item is replaced by its id and never appended twice
- A result or nested call stays hidden until the call it belongs to is known, so arrival order does not matter
- Imported history leads the items; the backend prefixes its ids so that events never touch it

Facts:
- An `item.appended` for an unknown item, a non-text item or beyond the known text is dropped: the next whole item brings it
- An item not seen before is added where it arrives, so an event for an item missing from a loaded list adds it out of its historical place; one older than the first loaded item is skipped while older pages are not loaded
- No event removes an item: turns dropped by a rewind go only when the items are loaded anew
- A loaded state starts without an open dialog; only a dialog event sets one
- The activity and a running call's output come only from live events; a reload of a running thread keeps them from the previous state
- Such a reload also keeps the texts of the message still being written that the read lacks: the streaming item and the same turn's reasoning and answer texts directly before it, in their order; none of them if the read holds the streaming item
- While a turn runs, the newest assistant or reasoning text is kept apart as streaming and joins the items when another new item follows or the status leaves running
- UI-only parts are taken out and placed again on every change, by their time
- An ended background process's output is paired with its injected-context item by name and time; output without such an item is not shown
- Engine notices become no transcript item; a failed turn adds an error notice unless the turn already shows one
- The factory's branch sync message shows as injected context with a one-line summary, and `<agent-notice>` blocks are stripped from user text
- Tools named with a `pi.custom/`, `pi.entry/` or `pi.widget/` prefix are extension output in older transcripts, not real calls
- Unknown item and event types are dropped without a warning, so a newer engine does not break loading; `session.deleted` changes nothing here
- A context fold's wire range `from`/`to` is renamed to `fromItemId`/`toItemId`, for its child folds too
- When the engine and a tool server set the same status key, the later one wins
- A UI-only part's item id is its index among all parts, so parts are skipped while placing, not filtered out before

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
| [`loadThreadState`](#interface-loadThreadState) | function | ×2 | ×2 | The state of a transcript just read, behind an imported thread's `history`. | `src/frontend/lib/client/state/transcript.ts:62-70` |
| [`applyThreadEvents`](#interface-applyThreadEvents) | function | ×1 | ×1 | `state` after `events`, in order. Returns `state` itself when `events` is empty. | `src/frontend/lib/client/state/transcript.ts:104-109` |
| [`emptyThreadState`](#interface-emptyThreadState) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/transcript.ts:17-32` |
| [`withEarlierItems`](#interface-withEarlierItems) | function | ×1 | ×1 | `state` with the older page `items` in front of its items; `earlier` is what that page still leaves out. | `src/frontend/lib/client/state/transcript.ts:73-87` |
| [`withLiveProgress`](#interface-withLiveProgress) | function | ×1 | ×1 | `state` read anew, with what only events tell kept from `previous`: the activity, a running call's output and the text… | `src/frontend/lib/client/state/transcript.ts:38-48` |
| [`withToolStatusLines`](#interface-withToolStatusLines) | function | ×1 | ×2 | `state` with the thread's tool-server status lines replaced and merged into `statusLines`. | `src/frontend/lib/client/state/transcript.ts:97-101` |
| [`withUiParts`](#interface-withUiParts) | function | ×1 | ×3 | `state` with the thread's UI-only parts replaced and placed among its items. | `src/frontend/lib/client/state/transcript.ts:90-94` |

<a id="interface-loadThreadState"></a>

**`loadThreadState`** · `src/frontend/lib/client/state/transcript.ts:62-70` · function · ×2 files · ×2 uses

```ts
export function loadThreadState(
  threadId: string, items: TranscriptItem[], status: ThreadStatus, history: ThreadItem[] = [],
): ThreadState
```

The state of a transcript just read, behind an imported thread's `history`.

<a id="interface-applyThreadEvents"></a>

**`applyThreadEvents`** · `src/frontend/lib/client/state/transcript.ts:104-109` · function · ×1 files · ×1 uses

```ts
export function applyThreadEvents(state: ThreadState, threadId: string, events: readonly EngineEvent[]): ThreadState
```

`state` after `events`, in order. Returns `state` itself when `events` is empty.

<a id="interface-emptyThreadState"></a>

**`emptyThreadState`** · `src/frontend/lib/client/state/transcript.ts:17-32` · function · ×1 files · ×1 uses

```ts
export function emptyThreadState(status: ThreadStatus = "idle"): ThreadState
```

<a id="interface-withEarlierItems"></a>

**`withEarlierItems`** · `src/frontend/lib/client/state/transcript.ts:73-87` · function · ×1 files · ×1 uses

```ts
export function withEarlierItems(state: ThreadState, threadId: string, items: TranscriptItem[], earlier: EarlierItems | null): ThreadState
```

`state` with the older page `items` in front of its items; `earlier` is what that page still leaves out.

<a id="interface-withLiveProgress"></a>

**`withLiveProgress`** · `src/frontend/lib/client/state/transcript.ts:38-48` · function · ×1 files · ×1 uses

```ts
export function withLiveProgress(state: ThreadState, threadId: string, previous: ThreadState): ThreadState
```

`state` read anew, with what only events tell kept from `previous`: the activity, a running call's output and the text
still being written.

<a id="interface-withToolStatusLines"></a>

**`withToolStatusLines`** · `src/frontend/lib/client/state/transcript.ts:97-101` · function · ×1 files · ×2 uses

```ts
export function withToolStatusLines(state: ThreadState, threadId: string, lines: ToolStatusLine[]): ThreadState
```

`state` with the thread's tool-server status lines replaced and merged into `statusLines`.

<a id="interface-withUiParts"></a>

**`withUiParts`** · `src/frontend/lib/client/state/transcript.ts:90-94` · function · ×1 files · ×3 uses

```ts
export function withUiParts(state: ThreadState, threadId: string, parts: UiPart[]): ThreadState
```

`state` with the thread's UI-only parts replaced and placed among its items.
