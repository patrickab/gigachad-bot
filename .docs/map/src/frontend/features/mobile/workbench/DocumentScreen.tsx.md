# `src/frontend/features/mobile/workbench/DocumentScreen.tsx`

The phone's view of one workbench document (`/m/document`): prepared like the desktop's workbench (`prepareWorkbench`),…

## Directory

- [`src/frontend/features/mobile/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/files/index.ts`](../files/index.ts.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`](DocumentChatSheet.tsx.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../../hooks/useFollowFiles.ts.md)
- [`src/frontend/hooks/useLatexBuild.ts`](../../../hooks/useLatexBuild.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../../lib/domain/latex.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/app/m/document/page.tsx`](../../../app/m/document/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentScreen`](#interface-DocumentScreen) | function | ×1 | ×1 | One workbench document by its listed path (stored key or disk path). | `src/frontend/features/mobile/workbench/DocumentScreen.tsx:37-79` |

<a id="interface-DocumentScreen"></a>

**`DocumentScreen`** · `src/frontend/features/mobile/workbench/DocumentScreen.tsx:37-79` · function · ×1 files · ×1 uses

```tsx
export function DocumentScreen({ listedPath }: { listedPath: string })
```

One workbench document by its listed path (stored key or disk path).
