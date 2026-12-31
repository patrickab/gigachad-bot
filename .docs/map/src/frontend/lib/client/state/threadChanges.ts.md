# `src/frontend/lib/client/state/threadChanges.ts`

Keeps values current that change with a thread: hears which threads changed and paces the reads this causes, among them…

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)
- [`src/frontend/lib/client/state/threadWorkspace.ts`](threadWorkspace.ts.md)
- [`src/frontend/lib/client/streams/pacedRuns.ts`](../streams/pacedRuns.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../streams/threadSocket.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](sessionRows.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`observeThreadChanges`](#interface-observeThreadChanges) | function | ×1 | ×1 | Hold the thread socket for `observer`, whose `onOpen` says that changes may have gone unheard. Returns the stop. | `src/frontend/lib/client/state/threadChanges.ts:9-34` |
| [`readOnThreadChanges`](#interface-readOnThreadChanges) | function | ×1 | ×1 | Run `read` now, after changes of threads, when some may have gone unheard, and again after a rejection; never twice at… | `src/frontend/lib/client/state/threadChanges.ts:44-52` |
| [`watchBriefings`](#interface-watchBriefings) | function | ×1 | ×1 | Read the briefings now and keep them current while anything watches; the watcher subscribes to `briefingsResource`.… | `src/frontend/lib/client/state/threadChanges.ts:66-76` |

<a id="interface-observeThreadChanges"></a>

**`observeThreadChanges`** · `src/frontend/lib/client/state/threadChanges.ts:9-34` · function · ×1 files · ×1 uses

```ts
export function observeThreadChanges(observer: Required<Pick<SocketObserver, "onThreadsChanged" | "onOpen">>): () => void
```

Hold the thread socket for `observer`, whose `onOpen` says that changes may have gone unheard. Returns the stop.

<a id="interface-readOnThreadChanges"></a>

**`readOnThreadChanges`** · `src/frontend/lib/client/state/threadChanges.ts:44-52` · function · ×1 files · ×1 uses

```ts
export function readOnThreadChanges(read: () => Promise<unknown>, { restMs, isConcerned = () => true }: ThreadReadOptions): PacedRuns
```

Run `read` now, after changes of threads, when some may have gone unheard, and again after a rejection; never twice at a time.

<a id="interface-watchBriefings"></a>

**`watchBriefings`** · `src/frontend/lib/client/state/threadChanges.ts:66-76` · function · ×1 files · ×1 uses

```ts
export function watchBriefings(): () => void
```

Read the briefings now and keep them current while anything watches; the watcher subscribes to `briefingsResource`. Returns the stop.
