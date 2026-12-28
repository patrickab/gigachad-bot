# `src/frontend/lib/platform/desktop.ts`

The native app's version of the platform layer: server choice, prod/dev mode, external links, zoom, self-update.

The native app is a Tauri shell (a Rust host with a system webview) around the same frontend. When the page loads inside it, this file connects the page to the Rust side and adds what a browser would otherwise supply: opening links in the system browser, page zoom and app updates.

Consumes:
- Tauri's injected internals global, called directly instead of through an `@tauri-apps/*` package
- The settings global (mode and server origin) that the Rust side defines before any page script
- Rust commands `desktop_settings_set`, `desktop_update_check`, `desktop_update_install`, and the opener and webview-zoom plugin commands
- localStorage for the page zoom and, once, the old server-origin key

Provides:
- Server origins normalized to scheme + host [+ port]: https when no scheme is typed, path and pasted quotes dropped
- Clicks and `window.open` calls to http(s) URLs of another origin open in the system browser
- The localStorage key names of zoom and old server origin, which the device-settings registry lists
- The attribute name by which an element that zooms itself keeps Ctrl+wheel from zooming the app
- A page served over https accepts only an https server origin, loopback excepted

Invariants:
- The opener plugin's own link handler stays off in Rust, or every external link opens twice
- The page writes mode and server origin only through `desktop_settings_set`; the Rust side also stores the mode itself when its dev menu or error view switches to prod
- `desktop_settings_set` answers success after asking for the app's restart, so code after a successful call must not be relied on
- The update check runs once per page load and only with a stored server origin; the app downloads and installs without asking, then relaunches, on Android once the app is left
- A surface that zooms itself carries `OWN_WHEEL_ATTRIBUTE`: the wheel handler runs before the surface's own, so it cannot go by `defaultPrevented`

State:
- Page zoom in localStorage under `page-zoom`, also changed by Ctrl+wheel
- The current zoom key and wheel handlers on the window object, so a module reload replaces them instead of adding a second pair

Facts:
- Creating the platform has side effects (link handler, zoom except on Android, migration, update); importing this file alone has none, which lets the device-settings registry and the wheel hook import its constants
- The link handler listens in the bubbling phase and skips prevented events, so links React handles stay in the app
- Zoom handlers listen in the capture phase, so an editor that stops the event cannot swallow them; xterm prevents and stops every wheel
- Over a marked element the wheel handler still prevents the default
- chat-ui's `MarkmapDiagram` writes the attribute as a literal, since the package cannot import from the app
- An intercepted `window.open` returns null: callers get no window handle for external URLs
- An invalid old server origin is dropped silently during migration
- A failed update only warns in the console and removes the "Updating…" pill
- The update check runs only as the page loads, because the relaunch would end a running turn
- `injectedSettings` also runs inline in the page, so it may use only its parameter

## Directory

- [`src/frontend/lib/platform/`](../platform.md)

## Imports

- [`src/frontend/lib/platform/browser.ts`](browser.ts.md)
- [`src/frontend/lib/platform/index.ts`](index.ts.md)

## Imported by

- [`src/frontend/hooks/useWheelGestures.ts`](../../hooks/useWheelGestures.ts.md)
- [`src/frontend/lib/clientSetup.ts`](../clientSetup.ts.md)
- [`src/frontend/lib/platform/index.ts`](index.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../settings/deviceSettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DesktopMode`](#interface-DesktopMode) | type | ×1 | ×2 |  | `src/frontend/lib/platform/desktop.ts:11` |
| [`DesktopSettings`](#interface-DesktopSettings) | interface | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:13-16` |
| [`OWN_WHEEL_ATTRIBUTE`](#interface-OWN_WHEEL_ATTRIBUTE) | constant | ×1 | ×2 | Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the app's zoom alone. | `src/frontend/lib/platform/desktop.ts:30` |
| [`SERVER_ORIGIN_STORAGE_KEY`](#interface-SERVER_ORIGIN_STORAGE_KEY) | constant | ×1 | ×1 | The old place of the server origin. | `src/frontend/lib/platform/desktop.ts:23` |
| [`ZOOM_STORAGE_KEY`](#interface-ZOOM_STORAGE_KEY) | constant | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:24` |
| [`createDesktopPlatform`](#interface-createDesktopPlatform) | function | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:242-273` |
| [`injectedSettings`](#interface-injectedSettings) | function | ×1 | ×2 | Its source also runs inline in the page (`themeStylesheetScript`): it may use only its parameter | `src/frontend/lib/platform/desktop.ts:76-78` |
| [`tauriInternals`](#interface-tauriInternals) | function | ×1 | ×1 | Tauri's internals when the page runs inside the desktop app, else undefined. | `src/frontend/lib/platform/desktop.ts:43-45` |
| [`DEFAULT_ZOOM`](#interface-DEFAULT_ZOOM) | constant | ×0 | ×0 | WebKitGTK renders at the desktop's scale only, where text is too small to read | `src/frontend/lib/platform/desktop.ts:26` |
| [`TauriInternals`](#interface-TauriInternals) | interface | ×0 | ×0 | The part of `window.__TAURI_INTERNALS__` this platform calls. | `src/frontend/lib/platform/desktop.ts:7-9` |
| [`UPDATING_INDICATOR_ID`](#interface-UPDATING_INDICATOR_ID) | constant | ×0 | ×0 |  | `src/frontend/lib/platform/desktop.ts:38` |
| [`normalizeServerOrigin`](#interface-normalizeServerOrigin) | function | ×0 | ×0 | `input` as scheme, host and port: https when no scheme is typed, any path dropped. Throws when it is no web address. | `src/frontend/lib/platform/desktop.ts:48-62` |
| [`storedZoom`](#interface-storedZoom) | function | ×0 | ×0 |  | `src/frontend/lib/platform/desktop.ts:140-143` |
| [`zoomForKey`](#interface-zoomForKey) | function | ×0 | ×0 | The zoom a key press asks for, null when the key is no zoom key. | `src/frontend/lib/platform/desktop.ts:151-164` |

<a id="interface-DesktopMode"></a>

**`DesktopMode`** · `src/frontend/lib/platform/desktop.ts:11` · type · ×1 files · ×2 uses

```ts
export type DesktopMode
```

<a id="interface-DesktopSettings"></a>

**`DesktopSettings`** · `src/frontend/lib/platform/desktop.ts:13-16` · interface · ×1 files · ×1 uses

```ts
export interface DesktopSettings
```

<a id="interface-OWN_WHEEL_ATTRIBUTE"></a>

**`OWN_WHEEL_ATTRIBUTE`** · `src/frontend/lib/platform/desktop.ts:30` · constant · ×1 files · ×2 uses

```ts
export const OWN_WHEEL_ATTRIBUTE
```

Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the app's zoom alone.

<a id="interface-SERVER_ORIGIN_STORAGE_KEY"></a>

**`SERVER_ORIGIN_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:23` · constant · ×1 files · ×1 uses

```ts
export const SERVER_ORIGIN_STORAGE_KEY
```

The old place of the server origin.

<a id="interface-ZOOM_STORAGE_KEY"></a>

**`ZOOM_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:24` · constant · ×1 files · ×1 uses

```ts
export const ZOOM_STORAGE_KEY
```

<a id="interface-createDesktopPlatform"></a>

**`createDesktopPlatform`** · `src/frontend/lib/platform/desktop.ts:242-273` · function · ×1 files · ×1 uses

```ts
export function createDesktopPlatform(page: Window, internals: TauriInternals): Platform
```

<a id="interface-injectedSettings"></a>

**`injectedSettings`** · `src/frontend/lib/platform/desktop.ts:76-78` · function · ×1 files · ×2 uses

```ts
export function injectedSettings(page: Window): InjectedGlobal | undefined
```

Its source also runs inline in the page (`themeStylesheetScript`): it may use only its parameter

<a id="interface-tauriInternals"></a>

**`tauriInternals`** · `src/frontend/lib/platform/desktop.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function tauriInternals(page: Window): TauriInternals | undefined
```

Tauri's internals when the page runs inside the desktop app, else undefined.

<a id="interface-DEFAULT_ZOOM"></a>

**`DEFAULT_ZOOM`** · `src/frontend/lib/platform/desktop.ts:26` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_ZOOM
```

WebKitGTK renders at the desktop's scale only, where text is too small to read

<a id="interface-TauriInternals"></a>

**`TauriInternals`** · `src/frontend/lib/platform/desktop.ts:7-9` · interface · ×0 files · ×0 uses

```ts
export interface TauriInternals
```

The part of `window.__TAURI_INTERNALS__` this platform calls.

<a id="interface-UPDATING_INDICATOR_ID"></a>

**`UPDATING_INDICATOR_ID`** · `src/frontend/lib/platform/desktop.ts:38` · constant · ×0 files · ×0 uses

```ts
export const UPDATING_INDICATOR_ID
```

<a id="interface-normalizeServerOrigin"></a>

**`normalizeServerOrigin`** · `src/frontend/lib/platform/desktop.ts:48-62` · function · ×0 files · ×0 uses

```ts
export function normalizeServerOrigin(input: string): string
```

`input` as scheme, host and port: https when no scheme is typed, any path dropped. Throws when it is no web address.

<a id="interface-storedZoom"></a>

**`storedZoom`** · `src/frontend/lib/platform/desktop.ts:140-143` · function · ×0 files · ×0 uses

```ts
export function storedZoom(): number
```

<a id="interface-zoomForKey"></a>

**`zoomForKey`** · `src/frontend/lib/platform/desktop.ts:151-164` · function · ×0 files · ×0 uses

```ts
export function zoomForKey(
  event: Pick<KeyboardEvent, "ctrlKey" | "metaKey" | "altKey" | "key"> & { code?: string },
  current: number,
): number | null
```

The zoom a key press asks for, null when the key is no zoom key.
