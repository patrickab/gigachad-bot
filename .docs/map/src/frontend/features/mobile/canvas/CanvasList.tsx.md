# `src/frontend/features/mobile/canvas/CanvasList.tsx`

The phone's list of canvases, the global ones first and then each project's.

Consumes:
- The shared project and document lists of the data layer, kept current while the list is shown

Provides:
- The rule that a document is a canvas when its path ends in `.canvas`, and the name it is listed under

Facts:
- Archived projects and projects without canvases are left out
- One project's failed document list shows its own error and leaves the others visible

## Directory

- [`src/frontend/features/mobile/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../../lib/domain/projects.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/app/m/canvas/page.tsx`](../../../app/m/canvas/page.tsx.md)
- [`src/frontend/app/m/canvases/page.tsx`](../../../app/m/canvases/page.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../files/FileBrowser.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasList`](#interface-CanvasList) | function | ×1 | ×1 | Every global and project canvas, grouped by project. | `src/frontend/features/mobile/canvas/CanvasList.tsx:31-44` |
| [`canvasName`](#interface-canvasName) | function | ×1 | ×1 | A canvas's name as listed: its display name without the `.canvas` extension. | `src/frontend/features/mobile/canvas/CanvasList.tsx:25-28` |
| [`isCanvasPath`](#interface-isCanvasPath) | function | ×1 | ×2 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:20-22` |

<a id="interface-CanvasList"></a>

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:31-44` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

Every global and project canvas, grouped by project.

<a id="interface-canvasName"></a>

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:25-28` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```

A canvas's name as listed: its display name without the `.canvas` extension.

<a id="interface-isCanvasPath"></a>

**`isCanvasPath`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:20-22` · function · ×1 files · ×2 uses

```tsx
export function isCanvasPath(path: string): boolean
```
