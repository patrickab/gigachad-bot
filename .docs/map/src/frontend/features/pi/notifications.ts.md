# `src/frontend/features/pi/notifications.ts`

System notifications for agent thread runs, started once by `AppShell` (port of omp-web's notification rules, MIT,…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/types.ts`](../threads/types.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startPiNotifications`](#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the runs of the user's threads; returns the stop. | `src/frontend/features/pi/notifications.ts:71-114` |
| [`PiNotificationTabs`](#interface-PiNotificationTabs) | interface | ×0 | ×0 | What the notifications need from the tabs. | `src/frontend/features/pi/notifications.ts:23-30` |
| [`ThreadRunEvent`](#interface-ThreadRunEvent) | interface | ×0 | ×0 |  | `src/frontend/features/pi/notifications.ts:17-20` |
| [`ThreadRunEventType`](#interface-ThreadRunEventType) | type | ×0 | ×0 |  | `src/frontend/features/pi/notifications.ts:15` |
| [`threadRunEvents`](#interface-threadRunEvents) | function | ×0 | ×0 | The run events between two reads: `previous` statuses by thread id, `threads` the new read. | `src/frontend/features/pi/notifications.ts:41-51` |

<a id="interface-startPiNotifications"></a>

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:71-114` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the runs of the user's threads; returns the stop.

<a id="interface-PiNotificationTabs"></a>

**`PiNotificationTabs`** · `src/frontend/features/pi/notifications.ts:23-30` · interface · ×0 files · ×0 uses

```ts
export interface PiNotificationTabs
```

What the notifications need from the tabs.

<a id="interface-ThreadRunEvent"></a>

**`ThreadRunEvent`** · `src/frontend/features/pi/notifications.ts:17-20` · interface · ×0 files · ×0 uses

```ts
export interface ThreadRunEvent
```

<a id="interface-ThreadRunEventType"></a>

**`ThreadRunEventType`** · `src/frontend/features/pi/notifications.ts:15` · type · ×0 files · ×0 uses

```ts
export type ThreadRunEventType
```

<a id="interface-threadRunEvents"></a>

**`threadRunEvents`** · `src/frontend/features/pi/notifications.ts:41-51` · function · ×0 files · ×0 uses

```ts
export function threadRunEvents(previous: ReadonlyMap<string, ThreadStatus>, threads: readonly ThreadSummary[]): ThreadRunEvent[]
```

The run events between two reads: `previous` statuses by thread id, `threads` the new read.
