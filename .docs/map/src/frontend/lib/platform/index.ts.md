# `src/frontend/lib/platform/index.ts`

The frontend's shared entry point for things that differ between the web browser and the Linux desktop app.

Feature code uses the platform object chosen here and never talks to Tauri, the desktop shell, itself. The data layer does not import it: `lib/clientSetup.ts` hands it the server address chosen here. The choice is made once, when the module loads.

Consumes:
- The presence of Tauri's injected globals, which decides for the desktop app

Provides:
- The contract both platforms fulfil: server origin, mode, external links, notifications, file picking
- A synchronous server origin: null in the browser and in an app without a chosen server

Invariants:
- Modules reach `@tauri-apps/*`, `__TAURI__` and `__TAURI_INTERNALS__` only inside this folder, which eslint enforces
- Setting origin or mode restarts the desktop app, so callers can act only on a refusal

State:
- One platform object per page, fixed at module load

Facts:
- Importing this module in the desktop app has side effects: it installs link and zoom handlers and may start an app update
- Without a `window` (static prerender) the browser platform is used
- A click on a notification runs no handler in the desktop app, and it cannot close one

## Directory

- [`src/frontend/lib/platform/`](../platform.md)

## Imports

- [`src/frontend/lib/platform/browser.ts`](browser.ts.md)
- [`src/frontend/lib/platform/desktop.ts`](desktop.ts.md)

## Imported by

- [`src/frontend/features/mobile/MobileClient.tsx`](../../features/mobile/MobileClient.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../../features/mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](../../features/settings/ServerAddress.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/threads/notifications.ts`](../../features/threads/notifications.ts.md)
- [`src/frontend/lib/clientSetup.ts`](../clientSetup.ts.md)
- [`src/frontend/lib/perf/view.ts`](../perf/view.ts.md)
- [`src/frontend/lib/platform/browser.ts`](browser.ts.md)
- [`src/frontend/lib/platform/desktop.ts`](desktop.ts.md)
- [`src/frontend/lib/storage.ts`](../storage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`platform`](#interface-platform) | constant | ×10 | ×22 |  | `src/frontend/lib/platform/index.ts:46` |
| [`Platform`](#interface-Platform) | interface | ×2 | ×2 |  | `src/frontend/lib/platform/index.ts:20-38` |
| [`NotificationDetails`](#interface-NotificationDetails) | interface | ×1 | ×1 |  | `src/frontend/lib/platform/index.ts:10-18` |
| [`DesktopMode`](desktop.ts.md#interface-DesktopMode) | re-export | ×0 | ×0 | from src/frontend/lib/platform/desktop.ts | `src/frontend/lib/platform/index.ts:6` |
| [`PlatformKind`](#interface-PlatformKind) | type | ×0 | ×0 |  | `src/frontend/lib/platform/index.ts:8` |

<a id="interface-platform"></a>

**`platform`** · `src/frontend/lib/platform/index.ts:46` · constant · ×10 files · ×22 uses

```ts
export const platform: Platform
```

<a id="interface-Platform"></a>

**`Platform`** · `src/frontend/lib/platform/index.ts:20-38` · interface · ×2 files · ×2 uses

```ts
export interface Platform
```

<a id="interface-NotificationDetails"></a>

**`NotificationDetails`** · `src/frontend/lib/platform/index.ts:10-18` · interface · ×1 files · ×1 uses

```ts
export interface NotificationDetails
```

<a id="interface-DesktopMode"></a>

**`DesktopMode`** · `src/frontend/lib/platform/index.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/platform/desktop.ts`](desktop.ts.md#interface-DesktopMode)

<a id="interface-PlatformKind"></a>

**`PlatformKind`** · `src/frontend/lib/platform/index.ts:8` · type · ×0 files · ×0 uses

```ts
export type PlatformKind
```
