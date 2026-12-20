# `src/frontend/lib/platform/desktop.ts`

The Tauri desktop platform, over the globals Tauri injects (no `@tauri-apps/*` package, contract desktop-app).

## Directory

- [`src/frontend/lib/platform/`](../platform.md)

## Imports

- [`src/frontend/lib/platform/browser.ts`](browser.ts.md)
- [`src/frontend/lib/platform/index.ts`](index.ts.md)

## Imported by

- [`src/frontend/app/layout.tsx`](../../app/layout.tsx.md)
- [`src/frontend/lib/platform/index.ts`](index.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../settings/deviceSettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SERVER_ORIGIN_STORAGE_KEY`](#interface-SERVER_ORIGIN_STORAGE_KEY) | constant | ×2 | ×2 |  | `src/frontend/lib/platform/desktop.ts:20` |
| [`ZOOM_STORAGE_KEY`](#interface-ZOOM_STORAGE_KEY) | constant | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:21` |
| [`createDesktopPlatform`](#interface-createDesktopPlatform) | function | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:164-186` |
| [`tauriInternals`](#interface-tauriInternals) | function | ×1 | ×1 | Tauri's internals when the page runs inside the desktop app, else undefined. | `src/frontend/lib/platform/desktop.ts:34-36` |
| [`DEFAULT_ZOOM`](#interface-DEFAULT_ZOOM) | constant | ×0 | ×0 | WebKitGTK renders at the desktop's scale only; the app's own default is a step larger so text stays readable | `src/frontend/lib/platform/desktop.ts:23` |
| [`TauriInternals`](#interface-TauriInternals) | interface | ×0 | ×0 | The part of `window.__TAURI_INTERNALS__` this platform calls. | `src/frontend/lib/platform/desktop.ts:14-16` |
| [`normalizeServerOrigin`](#interface-normalizeServerOrigin) | function | ×0 | ×0 | `input` as scheme + host [+ port]: https when no scheme is typed, any path (`/`, `/api`) dropped. | `src/frontend/lib/platform/desktop.ts:39-53` |
| [`storedZoom`](#interface-storedZoom) | function | ×0 | ×0 | The stored page zoom, the default when none or no valid one is stored. | `src/frontend/lib/platform/desktop.ts:104-107` |
| [`zoomForKey`](#interface-zoomForKey) | function | ×0 | ×0 |  | `src/frontend/lib/platform/desktop.ts:114-127` |

<a id="interface-SERVER_ORIGIN_STORAGE_KEY"></a>

**`SERVER_ORIGIN_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:20` · constant · ×2 files · ×2 uses

```ts
export const SERVER_ORIGIN_STORAGE_KEY
```

<a id="interface-ZOOM_STORAGE_KEY"></a>

**`ZOOM_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:21` · constant · ×1 files · ×1 uses

```ts
export const ZOOM_STORAGE_KEY
```

<a id="interface-createDesktopPlatform"></a>

**`createDesktopPlatform`** · `src/frontend/lib/platform/desktop.ts:164-186` · function · ×1 files · ×1 uses

```ts
export function createDesktopPlatform(page: Window, internals: TauriInternals): Platform
```

<a id="interface-tauriInternals"></a>

**`tauriInternals`** · `src/frontend/lib/platform/desktop.ts:34-36` · function · ×1 files · ×1 uses

```ts
export function tauriInternals(page: Window): TauriInternals | undefined
```

Tauri's internals when the page runs inside the desktop app, else undefined.

<a id="interface-DEFAULT_ZOOM"></a>

**`DEFAULT_ZOOM`** · `src/frontend/lib/platform/desktop.ts:23` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_ZOOM
```

WebKitGTK renders at the desktop's scale only; the app's own default is a step larger so text stays readable

<a id="interface-TauriInternals"></a>

**`TauriInternals`** · `src/frontend/lib/platform/desktop.ts:14-16` · interface · ×0 files · ×0 uses

```ts
export interface TauriInternals
```

The part of `window.__TAURI_INTERNALS__` this platform calls.

<a id="interface-normalizeServerOrigin"></a>

**`normalizeServerOrigin`** · `src/frontend/lib/platform/desktop.ts:39-53` · function · ×0 files · ×0 uses

```ts
export function normalizeServerOrigin(input: string): string
```

`input` as scheme + host [+ port]: https when no scheme is typed, any path (`/`, `/api`) dropped.

<a id="interface-storedZoom"></a>

**`storedZoom`** · `src/frontend/lib/platform/desktop.ts:104-107` · function · ×0 files · ×0 uses

```ts
export function storedZoom(): number
```

The stored page zoom, the default when none or no valid one is stored.

<a id="interface-zoomForKey"></a>

**`zoomForKey`** · `src/frontend/lib/platform/desktop.ts:114-127` · function · ×0 files · ×0 uses

```ts
export function zoomForKey(
  event: Pick<KeyboardEvent, "ctrlKey" | "metaKey" | "altKey" | "key"> & { code?: string },
  current: number,
): number | null
```
