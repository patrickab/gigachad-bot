# `src/frontend/features/mobile/canvas/CanvasList.tsx`

The phone's list of canvases, the global ones first and then each project's.

Consumes:
- The shared project and document lists of the data layer, kept current while the list is shown
- The shared file-kind rule, by which canvases are picked from a list's documents

Provides:
- The name a canvas is listed under, its file name without `.canvas`, which the canvas viewer page also titles itself with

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
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/app/m/canvas/page.tsx`](../../../app/m/canvas/page.tsx.md)
- [`src/frontend/app/m/canvases/page.tsx`](../../../app/m/canvases/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasList`](#interface-CanvasList) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:23-36` |
| [`canvasName`](#interface-canvasName) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:18-21` |

<a id="interface-CanvasList"></a>

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:23-36` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

<a id="interface-canvasName"></a>

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:18-21` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```
