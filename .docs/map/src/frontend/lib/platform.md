# `src/frontend/lib/platform`

Hides the differences between web browser and Linux desktop app from the rest of the frontend.

The same frontend runs in a normal browser and inside the desktop app, a native window around the page built with Tauri. Notifications, external links, file picking, the server address and the production or development mode work differently in each, so the rest of the frontend asks one platform object for them.

The object is chosen once, when the module loads: the desktop version if Tauri's injected globals are present, otherwise the browser version, which also serves the static prerender. Choosing the desktop version starts work at once: it takes over external links and page zoom, moves an old stored server address to its new place and checks for an app update. Setting the server address or mode restarts the desktop app, so the caller only ever hears back about a refusal; in the browser these calls fail, so callers check the platform first.

## Boundaries

- Tauri packages and globals are used only inside this directory; eslint enforces it
- Any part of the frontend may use the platform object; the device settings registry also reads the desktop version's storage key names

## Where to change

- Offer the frontend another capability that differs between browser and desktop app: `src/frontend/lib/platform/browser.ts`, `src/frontend/lib/platform/desktop.ts`, `src/frontend/lib/platform/index.ts`
- Change how notifications or file picking work, in the desktop app too: `src/frontend/lib/platform/browser.ts`

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`browser.ts`](platform/browser.ts.md) | The web-browser version of the platform layer, plus the notification and file-picker helpers the desktop app reuses. |
| [`desktop.ts`](platform/desktop.ts.md) | The Linux desktop app's version of the platform layer: server choice, prod/dev mode, external links, zoom, self-update. |
| [`index.ts`](platform/index.ts.md)     | The frontend's shared entry point for things that differ between the web browser and the Linux desktop app. |

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/settings/`](settings.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`platform`](platform/index.ts.md#interface-platform) | constant | ×9 | ×16 |  | `src/frontend/lib/platform/index.ts:40` |
| [`SERVER_ORIGIN_STORAGE_KEY`](platform/desktop.ts.md#interface-SERVER_ORIGIN_STORAGE_KEY) | constant | ×1 | ×1 | The old place of the server origin, read once for the migration only. | `src/frontend/lib/platform/desktop.ts:41` |
| [`ZOOM_STORAGE_KEY`](platform/desktop.ts.md#interface-ZOOM_STORAGE_KEY) | constant | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:42` |

**`platform`** · `src/frontend/lib/platform/index.ts:40` · constant · ×9 files · ×16 uses

```ts
export const platform: Platform
```

**`SERVER_ORIGIN_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:41` · constant · ×1 files · ×1 uses

```ts
export const SERVER_ORIGIN_STORAGE_KEY
```

The old place of the server origin, read once for the migration only.

**`ZOOM_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:42` · constant · ×1 files · ×1 uses

```ts
export const ZOOM_STORAGE_KEY
```
