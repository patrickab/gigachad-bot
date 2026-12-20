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

- [`src/frontend/app/`](../app.md)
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
| [`platform`](platform/index.ts.md#interface-platform) | constant | ×9 | ×13 |  | `src/frontend/lib/platform/index.ts:34` |
| [`SERVER_ORIGIN_STORAGE_KEY`](platform/desktop.ts.md#interface-SERVER_ORIGIN_STORAGE_KEY) | constant | ×2 | ×2 |  | `src/frontend/lib/platform/desktop.ts:20` |
| [`ZOOM_STORAGE_KEY`](platform/desktop.ts.md#interface-ZOOM_STORAGE_KEY) | constant | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:21` |

**`platform`** · `src/frontend/lib/platform/index.ts:34` · constant · ×9 files · ×13 uses

```ts
export const platform: Platform
```

**`SERVER_ORIGIN_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:20` · constant · ×2 files · ×2 uses

```ts
export const SERVER_ORIGIN_STORAGE_KEY
```

**`ZOOM_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:21` · constant · ×1 files · ×1 uses

```ts
export const ZOOM_STORAGE_KEY
```
