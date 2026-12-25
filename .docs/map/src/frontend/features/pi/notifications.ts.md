# `src/frontend/features/pi/notifications.ts`

Decides when desktop notifications tell the user that an agent thread finished, failed or waits for an answer

The app shell starts this once. It compares successive reads of the user's thread list, notifies about threads that are not in view, and marks the thread in view as read and closes its notifications. The platform layer shows them; a click asks the shell to open the thread, whether or not a tab shows it.

Consumes:
- The observed list of the user's threads with their status and title
- The tab state: which thread is in front, a tab's own title and how to open a thread
- The platform's notify and close by tag, which own permission, replacement and click handling

Provides:
- A start function that returns the stop, which also closes the notifications of the threads in the last read
- The pure comparison of two reads into run events, each carrying the thread's summary

Invariants:
- A thread seen for the first time raises nothing, so loading the app does not notify
- The thread the frontmost tab shows on a visible page never notifies, also when it came into view while the permission prompt was open

State:
- The last seen status per thread, in memory for as long as it runs

Facts:
- The tag is `<threadId>:<type>`, so a repeat of the same kind replaces the earlier notification where the platform can close one
- In the desktop app notifications cannot be closed or clicked, so reading a thread dismisses nothing there
- A notification is titled by the tab's own title, else the thread's title, else "Pi"
- Notifications come only while a page is open: there is no Web Push
- The thread list has no abort flag, so an interrupted run reads "Finished"
- A run that starts and ends between two reads is missed, because only status differences are seen

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startPiNotifications`](#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the runs of the user's threads; returns the stop. | `src/frontend/features/pi/notifications.ts:71-107` |
| [`PiNotificationTabs`](#interface-PiNotificationTabs) | interface | ×0 | ×0 | What the notifications need from the tabs. | `src/frontend/features/pi/notifications.ts:26-33` |
| [`ThreadRunEvent`](#interface-ThreadRunEvent) | interface | ×0 | ×0 |  | `src/frontend/features/pi/notifications.ts:20-23` |
| [`ThreadRunEventType`](#interface-ThreadRunEventType) | type | ×0 | ×0 |  | `src/frontend/features/pi/notifications.ts:18` |
| [`threadRunEvents`](#interface-threadRunEvents) | function | ×0 | ×0 | The run events between two reads: `previous` statuses by thread id, `threads` the new read. | `src/frontend/features/pi/notifications.ts:52-63` |

<a id="interface-startPiNotifications"></a>

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:71-107` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the runs of the user's threads; returns the stop.

<a id="interface-PiNotificationTabs"></a>

**`PiNotificationTabs`** · `src/frontend/features/pi/notifications.ts:26-33` · interface · ×0 files · ×0 uses

```ts
export interface PiNotificationTabs
```

What the notifications need from the tabs.

<a id="interface-ThreadRunEvent"></a>

**`ThreadRunEvent`** · `src/frontend/features/pi/notifications.ts:20-23` · interface · ×0 files · ×0 uses

```ts
export interface ThreadRunEvent
```

<a id="interface-ThreadRunEventType"></a>

**`ThreadRunEventType`** · `src/frontend/features/pi/notifications.ts:18` · type · ×0 files · ×0 uses

```ts
export type ThreadRunEventType
```

<a id="interface-threadRunEvents"></a>

**`threadRunEvents`** · `src/frontend/features/pi/notifications.ts:52-63` · function · ×0 files · ×0 uses

```ts
export function threadRunEvents(previous: ReadonlyMap<string, ThreadStatus>, threads: readonly ThreadSummary[]): ThreadRunEvent[]
```

The run events between two reads: `previous` statuses by thread id, `threads` the new read.
