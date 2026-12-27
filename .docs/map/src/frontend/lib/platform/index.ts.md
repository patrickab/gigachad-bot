# `src/frontend/lib/platform/index.ts`

The frontend's shared entry point for things that differ between the web browser and the Linux desktop app.

Feature code uses the platform object chosen here and never talks to Tauri, the desktop shell, itself. The data layer does not import it: `lib/clientSetup.ts` hands it the server address chosen here. The choice is made once, when the module loads.

Consumes:
- The presence of Tauri's injected globals, which decides for the desktop app

Provides:
- The contract both platforms fulfil: feature support, server origin, mode, external links, notifications, file picking
- A synchronous server origin: null in the browser and in an app without a chosen server

Invariants:
- Modules reach `@tauri-apps/*`, `__TAURI__` and `__TAURI_INTERNALS__` only inside this folder, which eslint enforces; the inline head script in `app/layout.tsx` is a string eslint does not see and reads the Tauri globals itself
- Setting origin or mode restarts the desktop app, so callers can act only on a refusal

State:
- One platform object per page, fixed at module load

Facts:
- Importing this module in the desktop app has side effects: it installs link and zoom handlers and may start an app update
- Without a `window` (static prerender) the browser platform is used
- Every feature counts as supported on both platforms today; the backend's own checks still apply on top

## Directory

- [`src/frontend/lib/platform/`](../platform.md)

## Imports

- [`src/frontend/lib/platform/browser.ts`](browser.ts.md)
- [`src/frontend/lib/platform/desktop.ts`](desktop.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../../features/mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](../../features/notebook/NotebookDocument.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/notifications.ts`](../../features/pi/notifications.ts.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](../../features/settings/ServerAddress.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/lib/clientSetup.ts`](../clientSetup.ts.md)
- [`src/frontend/lib/perf/view.ts`](../perf/view.ts.md)
- [`src/frontend/lib/platform/browser.ts`](browser.ts.md)
- [`src/frontend/lib/platform/desktop.ts`](desktop.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`platform`](#interface-platform) | constant | ×13 | ×25 |  | `src/frontend/lib/platform/index.ts:52` |
| [`Platform`](#interface-Platform) | interface | ×2 | ×2 |  | `src/frontend/lib/platform/index.ts:25-45` |
| [`NotificationDetails`](#interface-NotificationDetails) | interface | ×1 | ×1 |  | `src/frontend/lib/platform/index.ts:15-23` |
| [`DesktopMode`](desktop.ts.md#interface-DesktopMode) | re-export | ×0 | ×0 | from src/frontend/lib/platform/desktop.ts | `src/frontend/lib/platform/index.ts:9` |
| [`PlatformFeature`](#interface-PlatformFeature) | type | ×0 | ×0 | Features that need a desktop-class client; the backend's own checks (host access, Neovim installed) still apply on top. | `src/frontend/lib/platform/index.ts:13` |
| [`PlatformKind`](#interface-PlatformKind) | type | ×0 | ×0 |  | `src/frontend/lib/platform/index.ts:11` |

<a id="interface-platform"></a>

**`platform`** · `src/frontend/lib/platform/index.ts:52` · constant · ×13 files · ×25 uses

```ts
export const platform: Platform
```

<a id="interface-Platform"></a>

**`Platform`** · `src/frontend/lib/platform/index.ts:25-45` · interface · ×2 files · ×2 uses

```ts
export interface Platform
```

<a id="interface-NotificationDetails"></a>

**`NotificationDetails`** · `src/frontend/lib/platform/index.ts:15-23` · interface · ×1 files · ×1 uses

```ts
export interface NotificationDetails
```

<a id="interface-DesktopMode"></a>

**`DesktopMode`** · `src/frontend/lib/platform/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/platform/desktop.ts`](desktop.ts.md#interface-DesktopMode)

<a id="interface-PlatformFeature"></a>

**`PlatformFeature`** · `src/frontend/lib/platform/index.ts:13` · type · ×0 files · ×0 uses

```ts
export type PlatformFeature
```

Features that need a desktop-class client; the backend's own checks (host access, Neovim installed) still apply on top.

<a id="interface-PlatformKind"></a>

**`PlatformKind`** · `src/frontend/lib/platform/index.ts:11` · type · ×0 files · ×0 uses

```ts
export type PlatformKind
```
