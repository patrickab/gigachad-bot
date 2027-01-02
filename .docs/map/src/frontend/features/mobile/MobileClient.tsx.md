# `src/frontend/features/mobile/MobileClient.tsx`

Sets up the phone UI's data layer and performance recording, and in the installed app its session notifications.

The layout of `/m` wraps each phone page in it, so the setup runs whichever page is opened first.

Consumes:
- The browser platform of the data layer
- The session notifications the desktop UI also uses, imported only when they start
- The page's address, which tells which session is in view

Provides:
- A configured data layer and page recording from the moment its module loads
- In the installed app with a chosen server, system notifications about the user's sessions; the one in view raises none and is marked read
- Dropping the history entry a reload leaves behind from the image viewer

Invariants:
- The data setup stays an import side effect: a screen's first request goes out before its parents' effects run

Facts:
- Phone browsers get no notifications: Chrome on Android refuses `new Notification` from a page
- A click on a notification opens no session here: the app never reports the click
- Notifications name a session by its own title, as the phone has no tabs

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/features/mobile/routes.ts`](routes.ts.md)
- [`src/frontend/features/mobile/thread/ImageViewer.tsx`](thread/ImageViewer.tsx.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](../settings/ServerAddress.tsx.md)
- [`src/frontend/features/threads/notifications.ts`](../threads/notifications.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/clientSetup.ts`](../../lib/clientSetup.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)

## Imported by

- [`src/frontend/app/m/layout.tsx`](../../app/m/layout.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MobileClient`](#interface-MobileClient) | function | ×1 | ×2 |  | `src/frontend/features/mobile/MobileClient.tsx:32-36` |

<a id="interface-MobileClient"></a>

**`MobileClient`** · `src/frontend/features/mobile/MobileClient.tsx:32-36` · function · ×1 files · ×2 uses

```tsx
export function MobileClient({ children }: { children: ReactNode })
```
