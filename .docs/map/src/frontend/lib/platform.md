# `src/frontend/lib/platform`

Hides the differences between web browser and Linux desktop app from the rest of the frontend.

The same frontend runs in a normal browser and inside the desktop app, a native window around the page built with Tauri. External links, the server address and the production or development mode work differently in each. The rest of the frontend asks one platform object for the address and the mode, and for the file chooser of workspace uploads; external links need no call, since the desktop version catches link clicks and `window.open` itself. The object also offers notifications, but the notifications about agent runs in `src/frontend/features/pi/notifications.ts` use the Notification API directly.

The object is chosen once, when the module loads: the desktop version if Tauri's injected globals are present, otherwise the browser version, which also serves the static prerender. The desktop version takes the server address and mode from the settings the app injects into the page, and fails if there are none. Choosing it starts work at once: it takes over external links and, except on Android, page zoom, moves an old stored server address to its new place if none is set there, and checks for an app update if a server address is set. Ctrl+wheel zooms the desktop app except over an element that marks itself as zooming on its own. Setting the server address or mode restarts the desktop app, so the caller can count on an answer only for a refusal; in the browser these calls fail, so callers check the platform first.

## Boundaries

- Outside this directory eslint refuses Tauri packages and globals
- The theme stylesheet script of the page head (`themeStylesheetScript` in `lib/clientSetup.ts`) runs the source of `injectedSettings` of `desktop.ts` inline, so that function may use only its parameter
- Any part of the frontend except the data layer `src/frontend/lib/client` and the libraries in `src/frontend/packages` may use the platform object; the device settings registry and the wheel hook also read constants of the desktop version

## Where to change

- Offer the frontend another capability that differs between browser and desktop app: `src/frontend/lib/platform/browser.ts`, `src/frontend/lib/platform/desktop.ts`, `src/frontend/lib/platform/index.ts`
- Change the file chooser of workspace uploads, in the desktop app too: `src/frontend/lib/platform/browser.ts`

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`browser.ts`](platform/browser.ts.md) | The web-browser version of the platform layer, plus the notification and file-picker helpers the desktop app reuses. |
| [`desktop.ts`](platform/desktop.ts.md) | The native app's version of the platform layer: server choice, prod/dev mode, external links, zoom, self-update. |
| [`index.ts`](platform/index.ts.md)     | The frontend's shared entry point for things that differ between the web browser and the Linux desktop app. |

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/mobile/new/`](../features/mobile/new.md)
- [`src/frontend/features/mobile/sessions/`](../features/mobile/sessions.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/perf/`](perf.md)
- [`src/frontend/lib/settings/`](settings.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`platform`](platform/index.ts.md#interface-platform) | constant | ×13 | ×25 |  | `src/frontend/lib/platform/index.ts:52` |
| [`OWN_WHEEL_ATTRIBUTE`](platform/desktop.ts.md#interface-OWN_WHEEL_ATTRIBUTE) | constant | ×1 | ×2 | Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the app's zoom alone. Set by… | `src/frontend/lib/platform/desktop.ts:54` |
| [`SERVER_ORIGIN_STORAGE_KEY`](platform/desktop.ts.md#interface-SERVER_ORIGIN_STORAGE_KEY) | constant | ×1 | ×1 | The old place of the server origin, read once for the migration only. | `src/frontend/lib/platform/desktop.ts:44` |
| [`ZOOM_STORAGE_KEY`](platform/desktop.ts.md#interface-ZOOM_STORAGE_KEY) | constant | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:45` |

**`platform`** · `src/frontend/lib/platform/index.ts:52` · constant · ×13 files · ×25 uses

```ts
export const platform: Platform
```

**`OWN_WHEEL_ATTRIBUTE`** · `src/frontend/lib/platform/desktop.ts:54` · constant · ×1 files · ×2 uses

```ts
export const OWN_WHEEL_ATTRIBUTE
```

Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the app's zoom alone.
Set by `useWheelGestures`, read by this platform's wheel handler.

**`SERVER_ORIGIN_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:44` · constant · ×1 files · ×1 uses

```ts
export const SERVER_ORIGIN_STORAGE_KEY
```

The old place of the server origin, read once for the migration only.

**`ZOOM_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:45` · constant · ×1 files · ×1 uses

```ts
export const ZOOM_STORAGE_KEY
```
