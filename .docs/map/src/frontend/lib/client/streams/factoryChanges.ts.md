# `src/frontend/lib/client/streams/factoryChanges.ts`

Tells factory views over one WebSocket when the factory's state changed, so they re-read instead of polling.

The agent factory runs coding agents in the background. A notice says that something changed and on which topics (such as one task or wave); each listener then reads what it shows.

Consumes:
- The backend's factory change notices on `/api/factory/changes`

Provides:
- Paced runs of each listener after a notice and after a reconnect, for a listener with topics only when a notice holds one of them or carries none

Invariants:
- A listener that reads must return its promise, or its runs overlap
- Callers read on mount themselves: the first open runs no listener

Facts:
- Only `factory_changed` frames notify; other frames are ignored, as is text that is no JSON, which is also reported on the console
- A frame without a list of topic strings, as an older backend sends, means everything may have changed
- Each listener runs one at a time with 2 s of rest after it, because a read starts a factory process on the host
- Notices during a run or its rest become a single further run
- The socket stays 2 s after the last listener leaves, so a remount keeps it

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)
- [`src/frontend/lib/client/streams/pacedRuns.ts`](pacedRuns.ts.md)
- [`src/frontend/lib/client/streams/transports.ts`](transports.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](../state/factoryReads.ts.md)
- [`src/frontend/lib/client/state/factoryViews.ts`](../state/factoryViews.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryTopic`](#interface-FactoryTopic) | type | ×4 | ×6 | What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id. | `src/frontend/lib/client/streams/factoryChanges.ts:12-20` |
| [`observeFactoryChanges`](#interface-observeFactoryChanges) | function | ×3 | ×3 | Run `listener` after each change notice, with `topics` only after those that may concern one of them, and after a… | `src/frontend/lib/client/streams/factoryChanges.ts:49-62` |

<a id="interface-FactoryTopic"></a>

**`FactoryTopic`** · `src/frontend/lib/client/streams/factoryChanges.ts:12-20` · type · ×4 files · ×6 uses

```ts
export type FactoryTopic
```

What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id.

<a id="interface-observeFactoryChanges"></a>

**`observeFactoryChanges`** · `src/frontend/lib/client/streams/factoryChanges.ts:49-62` · function · ×3 files · ×3 uses

```ts
export function observeFactoryChanges(listener: () => unknown, topics?: readonly FactoryTopic[]): () => void
```

Run `listener` after each change notice, with `topics` only after those that may concern one of them, and after a
reconnect. Returns the unobserve.

A listener that reads must return its promise: runs never overlap and rest in between, so notices meanwhile become one
run. One that returns undefined read nothing, and the next notice runs it at once.
