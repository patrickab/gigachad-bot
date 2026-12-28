# `src/frontend/features/factory/panel/FactorySidebar.tsx`

The factory overview of a session: plans as a list or graph, what to decide and what was decided

Consumes:
- One read of the brainstorm, handed to the overview, and the repository's fast-lane tasks
- The open asks waiting on the owner

Provides:
- The overview with its release row, Tree and Graph views, Local and Global scopes, Decide inbox and "Decided for you"
- Opening a document or page, which the caller shows

Facts:
- A hidden overview reads neither the brainstorm, the fast-lane tasks nor the open asks
- Fast-lane cards use only tasks outside waves that the plan cards do not already show
- The performance record `open_plans` ends once the plans are drawn

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ElevatedContainer.tsx`](../../../components/ui/ElevatedContainer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](FactoryRelease.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/cardRuns.ts`](cardRuns.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/features/factory/panel/useFastLaneTasks.ts`](useFastLaneTasks.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)
- [`src/frontend/hooks/useOpenAsks.ts`](../../../hooks/useOpenAsks.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../pi/factory/FactoryOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactorySidebar`](#interface-FactorySidebar) | function | ×1 | ×2 | The factory of `repo` for the session `origin`. | `src/frontend/features/factory/panel/FactorySidebar.tsx:118-155` |
| [`FactoryBrainstorm`](#interface-FactoryBrainstorm) | function | ×0 | ×0 | The read error, the Decide inbox and the brainstorm's groups of cards. `scrollerRef` is the scrolling element around it. | `src/frontend/features/factory/panel/FactorySidebar.tsx:233-377` |
| [`listedCards`](#interface-listedCards) | function | ×0 | ×0 | A section's cards: brainstorm cards, then fast-lane cards; Landed mixes both by landing time, newest first, untimed… | `src/frontend/features/factory/panel/FactorySidebar.tsx:105-112` |

<a id="interface-FactorySidebar"></a>

**`FactorySidebar`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:118-155` · function · ×1 files · ×2 uses

```tsx
export function FactorySidebar({ brainstormRef, hasBrainstorm, origin, otherOwnIds = NO_IDS, isShown, error = null, planHere, pages, ...items }: {
  brainstormRef: BrainstormRef
  /** Whether the session itself plans; else the repository's plans show in full. */
  hasBrainstorm: boolean
  /** The session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. Null without a started session. */
  origin: string | null
  /** Further ids the session's records and tasks may carry as their owner. */
  otherOwnIds?: readonly string[]
  isShown: boolean
  /** Why the overview is not up to date. */
  error?: string | null
  /** Offers to plan in the session, for one that does not yet. */
  planHere?: ReactNode
  /** The buttons of the factory's other pages. */
  pages?: ReactNode
} & Pick<FactoryBrainstormProps, "onOpenItem" | "selectedId" | "revealDecisionId" | "onRevealed">)
```

The factory of `repo` for the session `origin`.

<a id="interface-FactoryBrainstorm"></a>

**`FactoryBrainstorm`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:233-377` · function · ×0 files · ×0 uses

```tsx
export function FactoryBrainstorm({
  brainstormRef, origin, scrollerRef, onOpenItem, selectedId = null, revealDecisionId = null, onRevealed, shownOwnerIds = null, isShown = true,
}: FactoryBrainstormProps)
```

The read error, the Decide inbox and the brainstorm's groups of cards.
`scrollerRef` is the scrolling element around it.

<a id="interface-listedCards"></a>

**`listedCards`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:105-112` · function · ×0 files · ×0 uses

```tsx
export function listedCards({ section, fastLaneCards }: ListedSection): ListedCard[]
```

A section's cards: brainstorm cards, then fast-lane cards; Landed mixes both by landing time, newest first, untimed last.
