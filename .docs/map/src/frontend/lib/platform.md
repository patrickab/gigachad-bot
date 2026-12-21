# `src/frontend/lib/platform`

?

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`browser.ts`](platform/browser.ts.md) | The browser platform, and the Web API helpers the desktop platform shares with it. |
| [`desktop.ts`](platform/desktop.ts.md) | The Tauri desktop platform, over the globals Tauri injects (no `@tauri-apps/*` package, contract desktop-app). |
| [`index.ts`](platform/index.ts.md)     | The frontend's one platform seam: the browser or the Tauri desktop app, resolved once at module load. |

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
