# `src/frontend/features/pi/FactorySidebar.tsx`

The factory panel beside a session: tabs for its plans, wave analytics and the docs its agents load.

This is where the owner follows and steers the agent factory from a session. The Plans tab shows the plans as a graph or, together with ideas and fast-lane tasks (single tasks outside a plan), as a list grouped into Planning, Building and Landed; above them what needs a decision, below them what was decided for the owner. Opening a plan or idea replaces both with its document until the owner goes back.

Consumes:
- The session's brainstorm reference and waves, from the caller
- The brainstorm answer and its derived overview, the repository's fast-lane tasks, and the backend's open structured asks
- The answer's optional `work` graph: without it there is neither a graph nor its switch
- The file panel's state: whether it is open and shows this tab
- An agent window host from context, used to open a plan's architect, a wave's orchestrator and a task's coder

Provides:
- The first pinned tab of the file panel
- Per-card action handlers, so a refused edit shows on the card it belongs to
- What the plan graph needs: the plans in scope, the edit behind a change, and what opens a node's details

Invariants:
- Tabs stay mounted while hidden so their state survives a switch; Docs mounts only on its first visit because its answer is large
- The plan graph mounts when it first shows and then stays mounted, hidden, else it loses its camera, selection and opened plans
- The set of plan ids given to the graph keeps its identity while its content is unchanged, else every live update lays the graph out again
- The brainstorm and the fast-lane tasks are read only while Plans is the open view and the panel is the shown tab of an open file panel, as each read is expensive for the host
- The release status is read in every view of the panel, but only while the panel is the shown tab of an open file panel
- The open document is keyed by its id only, so a re-read keeps its tab, scroll and drafts
- A new overview section must be assigned to a group, else it does not compile
- The Local scope narrows the list and the graph only; documents and references reach every card in both scopes

State:
- Open tab: per-user setting `factory_panel_tab`; Local or Global scope and Tree or Graph view: device settings
- Open document in localStorage under `brainstorm-document:<store>`; group toggles in localStorage `factory-plans-groups`, both read once at mount
- Refusals per card, section toggles, the Decide section's toggle per view, the expanded decision and scroll positions in memory only

Facts:
- The panel reads the shared brainstorm answer a second time only to know whether the graph's switch shows; that reader never starts a read
- The scroller is a grid so that its content stretches to the panel's height, and the graph sits in absolutely positioned content because a grown box gives percentage heights nothing to resolve against
- The Decide section starts open in the list and closed in the graph
- The structured asks are still polled while the panel is hidden
- A structured ask that names no session stays listed in Local scope: waves and tasks ask without one and must not go unseen
- Records and fast-lane tasks without an owner show only in Global scope
- A failed read of the structured asks empties them silently; the rest of the inbox stays
- Refusals of vanished cards are dropped during render, not in an effect, so none paints for a card already gone
- Scroll restoring and revealing a decision run in layout effects without dependencies, driven by pending refs: they must run after the render that shows the target

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/pi/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/pi/DecidedForYou.tsx`](DecidedForYou.tsx.md)
- [`src/frontend/features/pi/FactoryDocs.tsx`](FactoryDocs.tsx.md)
- [`src/frontend/features/pi/FactoryRelease.tsx`](FactoryRelease.tsx.md)
- [`src/frontend/features/pi/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)
- [`src/frontend/features/pi/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/pi/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/pi/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/pi/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/pi/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/pi/planGraph/LazyPlanGraph.ts`](planGraph/LazyPlanGraph.ts.md)
- [`src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/features/pi/useFastLaneTasks.ts`](useFastLaneTasks.ts.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](useSessionWaves.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../lib/domain/decisions.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/storage.ts`](../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadFactory.tsx`](useThreadFactory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryBrainstorm`](#interface-FactoryBrainstorm) | function | ×0 | ×0 | The read error, the Decide inbox and the brainstorm's groups of cards or plan graph, or the open document with the way… | `src/frontend/features/pi/FactorySidebar.tsx:367-586` |
| [`FactoryPanelContent`](#interface-FactoryPanelContent) | type | ×0 | ×0 | What the factory panel shows of the session's factory. | `src/frontend/features/pi/FactorySidebar.tsx:93` |
| [`FactorySidebar`](#interface-FactorySidebar) | function | ×0 | ×0 | The session's factory as the first tab of the tab's file panel; a new non-null `revealKey` shows it and expands the… | `src/frontend/features/pi/FactorySidebar.tsx:190-260` |
| [`PlanGroup`](#interface-PlanGroup) | type | ×0 | ×0 |  | `src/frontend/features/pi/FactorySidebar.tsx:113` |
| [`isPlanGroupOpenAtFirst`](#interface-isPlanGroupOpenAtFirst) | function | ×0 | ×0 | Whether a group the owner has not toggled shows open: Building always, Planning when it has cards, Landed never. | `src/frontend/features/pi/FactorySidebar.tsx:139-143` |
| [`listedCards`](#interface-listedCards) | function | ×0 | ×0 | A section's cards: brainstorm cards, then fast-lane cards; Landed mixes both by landing time, newest first, untimed… | `src/frontend/features/pi/FactorySidebar.tsx:172-179` |

<a id="interface-FactoryBrainstorm"></a>

**`FactoryBrainstorm`** · `src/frontend/features/pi/FactorySidebar.tsx:367-586` · function · ×0 files · ×0 uses

```tsx
export function FactoryBrainstorm({ brainstormRef, origin, scrollerRef, shownOwnerIds = null, view = "tree", isShown = true }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  scrollerRef: RefObject<HTMLDivElement | null>
  /** The list and the graph show only what these sessions own; null: everything. */
  shownOwnerIds?: ReadonlySet<string> | null
  /** `graph` falls back to the list while the answer has no `work`. */
  view?: PlanView
  /** False while mounted but hidden: the brainstorm and the fast-lane tasks are then not read. */
  isShown?: boolean
})
```

The read error, the Decide inbox and the brainstorm's groups of cards or plan graph, or the open document with the way back in their place.
`scrollerRef` is the panel's scrolling element, whose position the way to a document and back saves and restores.

<a id="interface-FactoryPanelContent"></a>

**`FactoryPanelContent`** · `src/frontend/features/pi/FactorySidebar.tsx:93` · type · ×0 files · ×0 uses

```tsx
export type FactoryPanelContent
```

What the factory panel shows of the session's factory.

<a id="interface-FactorySidebar"></a>

**`FactorySidebar`** · `src/frontend/features/pi/FactorySidebar.tsx:190-260` · function · ×0 files · ×0 uses

```tsx
export function FactorySidebar({ factory, origin = null, otherOwnIds = NO_IDS, revealKey = null, error = null }: {
  factory: FactoryPanelContent
  /** The factory session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. */
  origin?: string | null
  /** Further ids the session's records and tasks may carry as their owner. */
  otherOwnIds?: readonly string[]
  revealKey?: string | null
  /** Why the panel is not up to date, shown above the tabs. */
  error?: string | null
})
```

The session's factory as the first tab of the tab's file panel; a new non-null `revealKey` shows it and expands the panel.

- Plans: the brainstorm; Analytics: the session's waves; Docs: the agents' view of the brainstorm repo's map; each says so
  when it has nothing to show

<a id="interface-PlanGroup"></a>

**`PlanGroup`** · `src/frontend/features/pi/FactorySidebar.tsx:113` · type · ×0 files · ×0 uses

```tsx
export type PlanGroup
```

<a id="interface-isPlanGroupOpenAtFirst"></a>

**`isPlanGroupOpenAtFirst`** · `src/frontend/features/pi/FactorySidebar.tsx:139-143` · function · ×0 files · ×0 uses

```tsx
export function isPlanGroupOpenAtFirst(group: PlanGroup, cardCount: number): boolean
```

Whether a group the owner has not toggled shows open: Building always, Planning when it has cards, Landed never.

<a id="interface-listedCards"></a>

**`listedCards`** · `src/frontend/features/pi/FactorySidebar.tsx:172-179` · function · ×0 files · ×0 uses

```tsx
export function listedCards({ section, fastLaneCards }: ListedSection): ListedCard[]
```

A section's cards: brainstorm cards, then fast-lane cards; Landed mixes both by landing time, newest first, untimed last.
