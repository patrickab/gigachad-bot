# `src/frontend/features/threads/notifications.ts`

System notifications when a session of the user needs him or finished its work (rules in `notificationRules.ts`). The…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/composerTyping.ts`](composerTyping.ts.md)
- [`src/frontend/features/threads/notificationRules.ts`](notificationRules.ts.md)
- [`src/frontend/features/threads/sessionNews.ts`](sessionNews.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/mobile/MobileClient.tsx`](../mobile/MobileClient.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startPiNotifications`](#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the user's sessions; returns the stop. | `src/frontend/features/threads/notifications.ts:23-91` |
| [`PiNotificationTabs`](#interface-PiNotificationTabs) | interface | ×0 | ×0 |  | `src/frontend/features/threads/notifications.ts:11-18` |

<a id="interface-startPiNotifications"></a>

**`startPiNotifications`** · `src/frontend/features/threads/notifications.ts:23-91` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the user's sessions; returns the stop.

<a id="interface-PiNotificationTabs"></a>

**`PiNotificationTabs`** · `src/frontend/features/threads/notifications.ts:11-18` · interface · ×0 files · ×0 uses

```ts
export interface PiNotificationTabs
```
