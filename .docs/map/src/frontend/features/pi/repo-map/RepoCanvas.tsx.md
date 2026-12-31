# `src/frontend/features/pi/repo-map/RepoCanvas.tsx`

The drawing of a repository's map: files and directories as nested circles with their imports, to zoom into and to…

## Directory

- [`src/frontend/features/pi/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/components/ui/CenterCard.tsx`](../../../components/ui/CenterCard.tsx.md)
- [`src/frontend/features/pi/repo-map/repoCanvas.css`](repoCanvas.css.md)
- [`src/frontend/hooks/useThemeName.ts`](../../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/domain/repoMap.ts`](../../../lib/domain/repoMap.ts.md)
- [`src/frontend/lib/repo-map/canvas.ts`](../../../lib/repo-map/canvas.ts.md)
- [`src/frontend/lib/repo-map/nodes.ts`](../../../lib/repo-map/nodes.ts.md)

## Imported by

- [`src/frontend/features/pi/repo-map/RepoGraph.tsx`](RepoGraph.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RepoCanvas`](#interface-RepoCanvas) | function | ×1 | ×1 |  | `src/frontend/features/pi/repo-map/RepoCanvas.tsx:61-80` |

<a id="interface-RepoCanvas"></a>

**`RepoCanvas`** · `src/frontend/features/pi/repo-map/RepoCanvas.tsx:61-80` · function · ×1 files · ×1 uses

```tsx
export function RepoCanvas({ graph, selectedId, isShown, onSelect }: RepoCanvasProps)
```
