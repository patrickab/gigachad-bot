# `src/frontend/features/mobile/files/ArchitectureFileView.tsx`

The phone's read-only view of an architecture window (`graph/<slug>/<source>.c4`): the view the source opens in, drawn…

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/mobile/files/ViewControls.tsx`](ViewControls.tsx.md)
- [`src/frontend/features/mobile/files/architectureGeometry.ts`](architectureGeometry.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../../hooks/useElementSize.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/files/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureFileView`](#interface-ArchitectureFileView) | function | ×2 | ×1 | An architecture window's saved view, read-only, at full size. | `src/frontend/features/mobile/files/ArchitectureFileView.tsx:30-37` |

<a id="interface-ArchitectureFileView"></a>

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/ArchitectureFileView.tsx:30-37` · function · ×2 files · ×1 uses

```tsx
export function ArchitectureFileView({ path }: { path: string })
```

An architecture window's saved view, read-only, at full size.
