# `src/frontend/features/pi/notifications.ts`

Raises desktop notifications when an agent thread finishes, fails or waits for the user's answer

The app shell starts this once. It compares successive reads of the user's thread list, notifies about threads that are not in view, and marks the thread in view as read. A click on a notification focuses the window and asks the shell to open the thread, whether or not a tab shows it.

Consumes:
- The observed list of the user's threads with their status and title
- The tab state: which thread is in front, a tab's own title and how to open a thread
- The Notification API and its permission: the browser's, or in the desktop app the shim of tauri-plugin-notification

Provides:
- A start function that returns the stop
- The pure comparison of two reads into run events, each carrying the thread's summary

Invariants:
- A thread seen for the first time raises nothing, so loading the app does not notify
- The thread the frontmost tab shows on a visible page never notifies
- A notification without `close` must neither keep the next one from showing nor make the stop throw

State:
- The last seen status per thread and the latest notification per thread and kind, in memory for as long as it runs

Facts:
- The desktop app's notifications have no `close`, so a repeat does not close the earlier one there
- A notification is titled by the tab's own title, else the thread's title, else "Pi"
- Notifications come only while a page is open: there is no Web Push
- Permission is asked on the first event that would notify, not at start
- The thread list has no abort flag, so an interrupted run reads "Finished"
- A run that starts and ends between two reads is missed, because only status differences are seen

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startPiNotifications`](#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the runs of the user's threads; returns the stop. | `src/frontend/features/pi/notifications.ts:76-120` |
| [`PiNotificationTabs`](#interface-PiNotificationTabs) | interface | ×0 | ×0 | What the notifications need from the tabs. | `src/frontend/features/pi/notifications.ts:24-31` |
| [`ThreadRunEvent`](#interface-ThreadRunEvent) | interface | ×0 | ×0 |  | `src/frontend/features/pi/notifications.ts:18-21` |
| [`ThreadRunEventType`](#interface-ThreadRunEventType) | type | ×0 | ×0 |  | `src/frontend/features/pi/notifications.ts:16` |
| [`threadRunEvents`](#interface-threadRunEvents) | function | ×0 | ×0 | The run events between two reads: `previous` statuses by thread id, `threads` the new read. | `src/frontend/features/pi/notifications.ts:40-51` |

<a id="interface-startPiNotifications"></a>

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:76-120` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the runs of the user's threads; returns the stop.

<a id="interface-PiNotificationTabs"></a>

**`PiNotificationTabs`** · `src/frontend/features/pi/notifications.ts:24-31` · interface · ×0 files · ×0 uses

```ts
export interface PiNotificationTabs
```

What the notifications need from the tabs.

<a id="interface-ThreadRunEvent"></a>

**`ThreadRunEvent`** · `src/frontend/features/pi/notifications.ts:18-21` · interface · ×0 files · ×0 uses

```ts
export interface ThreadRunEvent
```

<a id="interface-ThreadRunEventType"></a>

**`ThreadRunEventType`** · `src/frontend/features/pi/notifications.ts:16` · type · ×0 files · ×0 uses

```ts
export type ThreadRunEventType
```

<a id="interface-threadRunEvents"></a>

**`threadRunEvents`** · `src/frontend/features/pi/notifications.ts:40-51` · function · ×0 files · ×0 uses

```ts
export function threadRunEvents(previous: ReadonlyMap<string, ThreadStatus>, threads: readonly ThreadSummary[]): ThreadRunEvent[]
```

The run events between two reads: `previous` statuses by thread id, `threads` the new read.
