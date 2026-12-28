# `src/frontend/features/factory/panel/FactoryGraphPage.tsx`

The graph of a repository's plans with the links between them, opened from the factory overview's head.

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/diagram/useUnchangedItems.ts`](../../../components/diagram/useUnchangedItems.ts.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts`](planGraph/LazyPlanGraph.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](../../pi/factory/ThreadItemPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryGraphPage`](#interface-FactoryGraphPage) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryGraphPage.tsx:19-54` |

<a id="interface-FactoryGraphPage"></a>

**`FactoryGraphPage`** · `src/frontend/features/factory/panel/FactoryGraphPage.tsx:19-54` · function · ×1 files · ×1 uses

```tsx
export function FactoryGraphPage({ brainstormRef, origin, ownIds, isShown = true, onOpenItem }: {
  brainstormRef: BrainstormRef
  origin: string | null
  /** The ids the page's session owns records as. */
  ownIds: readonly string[]
  isShown?: boolean
  onOpenItem: (target: DocumentTarget, title: string) => void
})
```
