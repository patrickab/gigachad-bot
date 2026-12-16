# `src/frontend/features/pi/notifications.ts`

System notifications for Pi runs, started once by `AppShell` (port of omp-web's notification rules, MIT,…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/sessionStore.ts`](sessionStore.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startPiNotifications`](#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the run events of the sessions this page attached; returns the stop. | `src/frontend/features/pi/notifications.ts:47-91` |
| [`PiNotificationTabs`](#interface-PiNotificationTabs) | interface | ×0 | ×0 | What the notifications need from the tabs. | `src/frontend/features/pi/notifications.ts:14-21` |

<a id="interface-startPiNotifications"></a>

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:47-91` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the run events of the sessions this page attached; returns the stop.

<a id="interface-PiNotificationTabs"></a>

**`PiNotificationTabs`** · `src/frontend/features/pi/notifications.ts:14-21` · interface · ×0 files · ×0 uses

```ts
export interface PiNotificationTabs
```

What the notifications need from the tabs.
