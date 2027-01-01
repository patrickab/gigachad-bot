# `src/frontend/features/factory/panel/FactoryGraphPage.tsx`

Page with the graph of all of a repository's plans and the links between them.

Consumes:
- The brainstorm's plan cards and graph inputs, read only while shown
- The page's session ids, to tell which plans are its own

Provides:
- A press on a card selects it and opens its page in the details view
- A Local or Global choice of plans, kept per device and shared with the factory overview

Facts:
- The Local/Global switch shows only when the sessions own a plan; without one all plans show whatever the stored choice
- A press beside the cards clears the selection

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/diagram/useUnchangedItems.ts`](../../../components/diagram/useUnchangedItems.ts.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/planGoals.ts`](planGoals.ts.md)
- [`src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts`](planGraph/LazyPlanGraph.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/FactoryPage.tsx`](../../pi/factory/FactoryPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryGraphPage`](#interface-FactoryGraphPage) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/FactoryGraphPage.tsx:24-64` |

<a id="interface-FactoryGraphPage"></a>

**`FactoryGraphPage`** · `src/frontend/features/factory/panel/FactoryGraphPage.tsx:24-64` · function · ×1 files · ×2 uses

```tsx
export function FactoryGraphPage({ brainstormRef, viewOf, origin, ownIds, openItemId, isShown, onOpenItem }: {
  brainstormRef: BrainstormRef
  viewOf: FactoryViewOf
  origin: string | null
  /** The ids the session owns records as; null for one without plans or waves. */
  ownIds: ReadonlySet<string> | null
  /** The entry whose page is open. */
  openItemId: string | null
  isShown: boolean
  onOpenItem: (id: string, title: string) => void
}): ReactNode
```
