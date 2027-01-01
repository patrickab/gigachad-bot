# `src/frontend/features/factory/panel/FactorySidebar.tsx`

The factory overview in a sidebar: ideas, plans and fast-lane tasks, what to decide and what was decided

Cards are grouped into Planning, Building and Landed; fast-lane tasks are those run without a plan. Whatever is clicked is opened by the caller, as a page beside the tab.

Consumes:
- The repository's brainstorm and fast-lane tasks, and the session's id and further owner ids
- The caller's `isShown`: a hidden overview does not read them

Provides:
- The overview with its release row, Local and Global scopes, Decide inbox, grouped cards and "Decided for you"
- A caller's way to reveal one decision, which is expanded and scrolled to
- The performance record `open_plans`, ended once the plans are drawn or cancelled when they cannot be read

State:
- The scope and the toggled groups are kept per device; section, inbox and decision toggles only while mounted

Facts:
- Without a brainstorm of its own a session gets no Local/Global switch and sees everything
- Local narrows cards, decisions and fast-lane tasks to what the session ids own
- Cards are sorted and built only for open groups, as drawing one builds its plan's tree
- No group shows while loading, as empty groups would read as no plans
- Card error messages are pruned during render, not in an effect, so none paints for a card already gone
- The content is keyed by repository so that no state carries over to another brainstorm

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/ListRow.tsx`](../../../components/ui/ListRow.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](FactoryRelease.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](FactoryTree.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/cardRuns.ts`](cardRuns.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/factory/panel/factoryList.ts`](factoryList.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/factory/panel/useFastLaneTasks.ts`](useFastLaneTasks.ts.md)
- [`src/frontend/features/factory/panel/useLastLook.ts`](useLastLook.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/useStoredJson.ts`](../../../hooks/useStoredJson.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../pi/factory/FactoryOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactorySidebar`](#interface-FactorySidebar) | function | ×1 | ×2 | The tree of the brainstorm's repository, read only while `isShown`. | `src/frontend/features/factory/panel/FactorySidebar.tsx:60-95` |
| [`FactoryList`](#interface-FactoryList) | function | ×0 | ×0 | What waits for the owner, then the groups of plans, ideas and fast-lane tasks. | `src/frontend/features/factory/panel/FactorySidebar.tsx:148-225` |

<a id="interface-FactorySidebar"></a>

**`FactorySidebar`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:60-95` · function · ×1 files · ×2 uses

```tsx
export function FactorySidebar({ brainstormRef, viewOf, ownIds, origin, isShown, error = null, planHere, onOpenAnalytics, ...items }: FactoryListProps & {
  brainstormRef: BrainstormRef
  viewOf: FactoryViewOf
  /** The ids the session owns records and tasks as; null for one without plans or waves, which gets no Local. */
  ownIds: ReadonlySet<string> | null
  /** The session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. Null without a started session. */
  origin: string | null
  isShown: boolean
  /** Why the overview is not up to date. */
  error?: string | null
  /** Offers to plan in the session, for one that does not yet. */
  planHere?: ReactNode
  onOpenAnalytics: () => void
})
```

The tree of the brainstorm's repository, read only while `isShown`.

<a id="interface-FactoryList"></a>

**`FactoryList`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:148-225` · function · ×0 files · ×0 uses

```tsx
export function FactoryList({ repo, pages, origin, onOpenItem, selectedId, shownOwnerIds, isShown }: FactoryListProps & {
  repo: string
  pages: PlanPages
  origin: string | null
  /** Narrows everything shown to what these sessions own; null: everything. */
  shownOwnerIds: ReadonlySet<string> | null
  /** False while mounted but hidden: the fast-lane tasks are then not read. */
  isShown: boolean
})
```

What waits for the owner, then the groups of plans, ideas and fast-lane tasks.
