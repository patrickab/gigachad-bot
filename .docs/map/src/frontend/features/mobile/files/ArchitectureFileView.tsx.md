# `src/frontend/features/mobile/files/ArchitectureFileView.tsx`

Shows an architecture diagram read-only on the phone, with touch pan, pinch zoom and a fit button.

The desktop draws these diagrams with an editor that the phone UI may not import, so this file draws the saved boxes and connections itself as plain SVG.

Consumes:
- The architecture workspace from the backend, whose nodes already carry the saved layout
- An architecture file path, which names both the workspace and the source to show
- The touch camera hook shared with the phone's canvas viewer, held to this diagram's own scale limits

Provides:
- Shows the view the source opens in on the desktop, with the same fallback for an empty source; an unlisted one falls back too, where the desktop says the file no longer exists

State:
- The camera in component state; fitted once per view, later resizes keep what the user chose

Facts:
- The workspace is read once; changes made elsewhere appear only after reopening
- Enclosing frames are drawn first so the boxes inside stay on top

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/mobile/canvas/useTouchCamera.ts`](../canvas/useTouchCamera.ts.md)
- [`src/frontend/features/mobile/files/ViewControls.tsx`](ViewControls.tsx.md)
- [`src/frontend/features/mobile/files/architectureGeometry.ts`](architectureGeometry.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/hooks/useElementSize.ts`](../../../hooks/useElementSize.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../../lib/domain/viewport.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/files/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureFileView`](#interface-ArchitectureFileView) | function | ×2 | ×1 |  | `src/frontend/features/mobile/files/ArchitectureFileView.tsx:28-36` |

<a id="interface-ArchitectureFileView"></a>

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/ArchitectureFileView.tsx:28-36` · function · ×2 files · ×1 uses

```tsx
export function ArchitectureFileView({ path }: { path: string })
```
