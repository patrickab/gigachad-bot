# `src/frontend/features/factory/panel/FactorySidebar.tsx`

The factory panel of a session, with the Plans view: the brainstorm as cards or graph, its documents and Decide inbox.

Consumes:
- The shared reads of the brainstorm and of the repository's fast-lane tasks
- The open asks waiting on the owner

Provides:
- The panel tab of a factory session
- The list, graph and open-document views of a repository's brainstorm

Facts:
- A hidden panel reads neither the brainstorm, the fast-lane tasks nor the open asks
- Fast-lane cards use only tasks outside waves that the plan cards do not already show
- The performance record `open_plans` ends once the plans are drawn

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../editor/FilePanel.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](FactoryDocs.tsx.md)
- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](FactoryRelease.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/factory/panel/factoryTab.ts`](factoryTab.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts`](planGraph/LazyPlanGraph.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/features/factory/panel/useFastLaneTasks.ts`](useFastLaneTasks.ts.md)
- [`src/frontend/features/factory/panel/useSessionWaves.ts`](useSessionWaves.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](../../../hooks/useFactoryRead.ts.md)
- [`src/frontend/hooks/useOpenAsks.ts`](../../../hooks/useOpenAsks.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadFactory.tsx`](../../pi/useThreadFactory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryBrainstorm`](#interface-FactoryBrainstorm) | function | ×0 | ×0 | The read error, the Decide inbox and the brainstorm's groups of cards or plan graph, or the open document with the way… | `src/frontend/features/factory/panel/FactorySidebar.tsx:372-611` |
| [`FactoryPanelContent`](#interface-FactoryPanelContent) | type | ×0 | ×0 | What the factory panel shows of the session's factory. | `src/frontend/features/factory/panel/FactorySidebar.tsx:95` |
| [`FactorySidebar`](#interface-FactorySidebar) | function | ×0 | ×0 | The session's factory as the first tab of the tab's file panel; a new non-null `revealKey` shows it and expands the… | `src/frontend/features/factory/panel/FactorySidebar.tsx:186-260` |
| [`listedCards`](#interface-listedCards) | function | ×0 | ×0 | A section's cards: brainstorm cards, then fast-lane cards; Landed mixes both by landing time, newest first, untimed… | `src/frontend/features/factory/panel/FactorySidebar.tsx:168-175` |

<a id="interface-FactoryBrainstorm"></a>

**`FactoryBrainstorm`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:372-611` · function · ×0 files · ×0 uses

```tsx
export function FactoryBrainstorm({ brainstormRef, origin, scrollerRef, shownOwnerIds = null, view = "tree", isShown = true, discussion = null }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  scrollerRef: RefObject<HTMLDivElement | null>
  /** The list and the graph show only what these sessions own; null: everything. */
  shownOwnerIds?: ReadonlySet<string> | null
  /** `graph` falls back to the list while the answer has no `work`. */
  view?: PlanView
  /** False while mounted but hidden: the brainstorm, the fast-lane tasks and the open asks are then not read. */
  isShown?: boolean
  discussion?: PlanDiscussion | null
})
```

The read error, the Decide inbox and the brainstorm's groups of cards or plan graph, or the open document with the way back in their place.
`scrollerRef` is the panel's scrolling element, whose position the way to a document and back saves and restores.

<a id="interface-FactoryPanelContent"></a>

**`FactoryPanelContent`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:95` · type · ×0 files · ×0 uses

```tsx
export type FactoryPanelContent
```

What the factory panel shows of the session's factory.

<a id="interface-FactorySidebar"></a>

**`FactorySidebar`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:186-260` · function · ×0 files · ×0 uses

```tsx
export function FactorySidebar({ factory, origin = null, otherOwnIds = NO_IDS, revealKey = null, error = null, discussion = null }: {
  factory: FactoryPanelContent
  /** The factory session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. */
  origin?: string | null
  /** Further ids the session's records and tasks may carry as their owner. */
  otherOwnIds?: readonly string[]
  revealKey?: string | null
  /** Why the panel is not up to date, shown above the tabs. */
  error?: string | null
  /** The chat beside the panel, which a document's selected text is discussed with. */
  discussion?: PlanDiscussion | null
})
```

The session's factory as the first tab of the tab's file panel; a new non-null `revealKey` shows it and expands the panel.

- Plans: the brainstorm; Analytics: all waves of the machine, or one; Docs: the agents' view of the brainstorm repo's map; each says so
  when it has nothing to show

<a id="interface-listedCards"></a>

**`listedCards`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:168-175` · function · ×0 files · ×0 uses

```tsx
export function listedCards({ section, fastLaneCards }: ListedSection): ListedCard[]
```

A section's cards: brainstorm cards, then fast-lane cards; Landed mixes both by landing time, newest first, untimed last.
