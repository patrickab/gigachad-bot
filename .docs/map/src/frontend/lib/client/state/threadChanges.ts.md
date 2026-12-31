# `src/frontend/lib/client/state/threadChanges.ts`

Hears which threads changed, for the lists of sessions.

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../streams/threadSocket.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](sessionRows.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`observeThreadChanges`](#interface-observeThreadChanges) | function | ×1 | ×1 | Hold the thread socket for `observer`, whose `onOpen` says that changes may have gone unheard. Returns the stop. | `src/frontend/lib/client/state/threadChanges.ts:6-31` |

<a id="interface-observeThreadChanges"></a>

**`observeThreadChanges`** · `src/frontend/lib/client/state/threadChanges.ts:6-31` · function · ×1 files · ×1 uses

```ts
export function observeThreadChanges(observer: Required<Pick<SocketObserver, "onThreadsChanged" | "onOpen">>): () => void
```

Hold the thread socket for `observer`, whose `onOpen` says that changes may have gone unheard. Returns the stop.
