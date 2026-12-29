# `src/frontend/features/factory/panel/FactoryItemPage.tsx`

The page of one entry of the factory overview, a plan, idea, wave or task: its document and state, or its plan's tree…

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/diagram/useUnchangedItems.ts`](../../../components/diagram/useUnchangedItems.ts.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/cardRuns.ts`](cardRuns.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts`](planGraph/LazyPlanGraph.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](../../pi/factory/ThreadItemPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryItemPage`](#interface-FactoryItemPage) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryItemPage.tsx:45-152` |

<a id="interface-FactoryItemPage"></a>

**`FactoryItemPage`** · `src/frontend/features/factory/panel/FactoryItemPage.tsx:45-152` · function · ×1 files · ×1 uses

```tsx
export function FactoryItemPage({ brainstormRef, origin, itemId, tab, view, onSelectTab, onSelectView, isShown, discussion, onOpenItem, onShowDecision }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  /** The id of a plan, idea, wave or task. */
  itemId: string
  tab: DocumentTab
  view: DocumentView
  /** Shows the document on `tab`. */
  onSelectTab: (tab: DocumentTab) => void
  onSelectView: (view: DocumentView) => void
  isShown: boolean
  discussion: PlanDiscussion | null
  onOpenItem: (target: DocumentTarget, title: string) => void
  onShowDecision: (decisionId: string) => void
})
```
