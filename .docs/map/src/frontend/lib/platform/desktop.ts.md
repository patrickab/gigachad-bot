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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SERVER_ORIGIN_STORAGE_KEY`](#interface-SERVER_ORIGIN_STORAGE_KEY) | constant | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:18` |
| [`createDesktopPlatform`](#interface-createDesktopPlatform) | function | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:79-100` |
| [`tauriInternals`](#interface-tauriInternals) | function | ×1 | ×1 | Tauri's internals when the page runs inside the desktop app, else undefined. | `src/frontend/lib/platform/desktop.ts:24-26` |
| [`TauriInternals`](#interface-TauriInternals) | interface | ×0 | ×0 | The part of `window.__TAURI_INTERNALS__` this platform calls. | `src/frontend/lib/platform/desktop.ts:12-14` |
| [`normalizeServerOrigin`](#interface-normalizeServerOrigin) | function | ×0 | ×0 | `input` as scheme + host [+ port]: https when no scheme is typed, any path (`/`, `/api`) dropped. | `src/frontend/lib/platform/desktop.ts:29-40` |

<a id="interface-SERVER_ORIGIN_STORAGE_KEY"></a>

**`SERVER_ORIGIN_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:18` · constant · ×1 files · ×1 uses

```ts
export const SERVER_ORIGIN_STORAGE_KEY
```

<a id="interface-createDesktopPlatform"></a>

**`createDesktopPlatform`** · `src/frontend/lib/platform/desktop.ts:79-100` · function · ×1 files · ×1 uses

```ts
export function createDesktopPlatform(page: Window, internals: TauriInternals): Platform
```

<a id="interface-tauriInternals"></a>

**`tauriInternals`** · `src/frontend/lib/platform/desktop.ts:24-26` · function · ×1 files · ×1 uses

```ts
export function tauriInternals(page: Window): TauriInternals | undefined
```

Tauri's internals when the page runs inside the desktop app, else undefined.

<a id="interface-TauriInternals"></a>

**`TauriInternals`** · `src/frontend/lib/platform/desktop.ts:12-14` · interface · ×0 files · ×0 uses

```ts
export interface TauriInternals
```

The part of `window.__TAURI_INTERNALS__` this platform calls.

<a id="interface-normalizeServerOrigin"></a>

**`normalizeServerOrigin`** · `src/frontend/lib/platform/desktop.ts:29-40` · function · ×0 files · ×0 uses

```ts
export function normalizeServerOrigin(input: string): string
```

`input` as scheme + host [+ port]: https when no scheme is typed, any path (`/`, `/api`) dropped.
