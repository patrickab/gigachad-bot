# `src/frontend/lib/platform`

Hides the differences between web browser and the native app (Linux, Windows, Android) from the rest of the frontend.

The same frontend runs in a normal browser and inside the native app for Linux, Windows and Android, a window around the page built with Tauri; the code calls all three "desktop". External links, the server address and the production or development mode work differently there. The rest of the frontend asks one platform object for the address and the mode, for system notifications and for the file chooser of workspace uploads; external links need no call, since the desktop version catches link clicks and `window.open` itself.

The object is chosen once, when the module loads: the desktop version if Tauri's injected globals are present, otherwise the browser version, which also serves the static prerender. The desktop version takes the server address and mode from the settings the app injects into the page, and fails if there are none. Choosing it starts work at once: it takes over external links and, except on Android, page zoom, and checks for an app update if a server address is set; on Windows an update is installed only once the user clicks it. Ctrl+wheel zooms the app except over an element that marks itself as zooming on its own. Setting the server address or mode restarts the app, so the caller can count on an answer only for a refusal; in the browser these calls fail, so callers check the platform first.

## Boundaries

- Outside this directory eslint refuses Tauri packages and globals
- The theme stylesheet script of the page head (`themeStylesheetScript` in `lib/clientSetup.ts`) runs the source of `injectedSettings` of `desktop.ts` inline, so that function may use only its parameter
- Any part of the frontend except the data layer `src/frontend/lib/client` and the libraries in `src/frontend/packages` may use the platform object; the device settings registry also reads the desktop version's zoom key

## Where to change

- Offer the frontend another capability that differs between browser and native app: `src/frontend/lib/platform/browser.ts`, `src/frontend/lib/platform/desktop.ts`, `src/frontend/lib/platform/index.ts`
- Change the file chooser of workspace uploads or how notifications are shown, in the native app too: `src/frontend/lib/platform/browser.ts`
- Change when the native app offers or installs an update: `src/frontend/lib/platform/desktop.ts`

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`browser.ts`](platform/browser.ts.md) | The web-browser version of the platform layer, plus the notification and file-picker helpers the desktop app reuses. |
| [`desktop.ts`](platform/desktop.ts.md) | The native app's version of the platform layer: server choice, prod/dev mode, external links, zoom, self-update. |
| [`index.ts`](platform/index.ts.md)     | The frontend's shared entry point for things that differ between the web browser and the Linux desktop app. |

## Imports from

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/mobile/`](../features/mobile.md)
- [`src/frontend/features/mobile/new/`](../features/mobile/new.md)
- [`src/frontend/features/mobile/sessions/`](../features/mobile/sessions.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/threads/`](../features/threads.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/perf/`](perf.md)
- [`src/frontend/lib/settings/`](settings.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`platform`](platform/index.ts.md#interface-platform) | constant | ×10 | ×22 |  | `src/frontend/lib/platform/index.ts:46` |
| [`DesktopSettings`](platform/desktop.ts.md#interface-DesktopSettings) | interface | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:14-17` |
| [`ZOOM_STORAGE_KEY`](platform/desktop.ts.md#interface-ZOOM_STORAGE_KEY) | constant | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:23` |
| [`injectedSettings`](platform/desktop.ts.md#interface-injectedSettings) | function | ×1 | ×2 | Its source also runs inline in the page (`themeStylesheetScript`): it may use only its parameter | `src/frontend/lib/platform/desktop.ts:73-75` |

**`platform`** · `src/frontend/lib/platform/index.ts:46` · constant · ×10 files · ×22 uses

```ts
export const platform: Platform
```

**`DesktopSettings`** · `src/frontend/lib/platform/desktop.ts:14-17` · interface · ×1 files · ×1 uses

```ts
export interface DesktopSettings
```

**`ZOOM_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:23` · constant · ×1 files · ×1 uses

```ts
export const ZOOM_STORAGE_KEY
```

**`injectedSettings`** · `src/frontend/lib/platform/desktop.ts:73-75` · function · ×1 files · ×2 uses

```ts
export function injectedSettings(page: Window): InjectedGlobal | undefined
```

Its source also runs inline in the page (`themeStylesheetScript`): it may use only its parameter
