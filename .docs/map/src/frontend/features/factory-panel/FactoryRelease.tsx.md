# `src/frontend/features/factory-panel/FactoryRelease.tsx`

The Factory sidebar's release indicator: whether the running factory is behind its repository's master, and promoting…

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryReleaseRow`](#interface-FactoryReleaseRow) | function | ×1 | ×2 | The sidebar's tab row (`children`), tinted with a promote button while the factory is behind its master. | `src/frontend/features/factory-panel/FactoryRelease.tsx:60-89` |

<a id="interface-FactoryReleaseRow"></a>

**`FactoryReleaseRow`** · `src/frontend/features/factory-panel/FactoryRelease.tsx:60-89` · function · ×1 files · ×2 uses

```tsx
export function FactoryReleaseRow({ isShown, children }: {
  /** False while mounted but hidden: the release status is then not read. */
  isShown: boolean
  children: ReactNode
})
```

The sidebar's tab row (`children`), tinted with a promote button while the factory is behind its master.
