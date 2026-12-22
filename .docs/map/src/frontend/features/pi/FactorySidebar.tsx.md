# `src/frontend/features/pi/FactorySidebar.tsx`

The factory panel of a factory session (a Pi session or an agent thread, ./useThreadFactory), the first pinned tab of…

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
- [`src/frontend/features/pi/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/features/pi/useFastLaneTasks.ts`](useFastLaneTasks.ts.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](useSessionWaves.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../lib/domain/decisions.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/storage.ts`](../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadFactory.tsx`](useThreadFactory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactorySidebar`](#interface-FactorySidebar) | function | ×1 | ×1 | The session's factory as the first tab of the tab's file panel; a new non-null `revealKey` shows it and expands the… | `src/frontend/features/pi/FactorySidebar.tsx:169-232` |
| [`FactoryBrainstorm`](#interface-FactoryBrainstorm) | function | ×0 | ×0 | The read error, the Decide inbox and the brainstorm's groups of cards, or the open document with the way back in their… | `src/frontend/features/pi/FactorySidebar.tsx:336-522` |
| [`FactoryPanelContent`](#interface-FactoryPanelContent) | type | ×0 | ×0 | What the factory panel shows of the session's factory. | `src/frontend/features/pi/FactorySidebar.tsx:80` |
| [`PlanGroup`](#interface-PlanGroup) | type | ×0 | ×0 |  | `src/frontend/features/pi/FactorySidebar.tsx:92` |
| [`isPlanGroupOpenAtFirst`](#interface-isPlanGroupOpenAtFirst) | function | ×0 | ×0 | Whether a group the owner has not toggled shows open: Building always, Planning when it has cards, Landed never. | `src/frontend/features/pi/FactorySidebar.tsx:118-122` |
| [`listedCards`](#interface-listedCards) | function | ×0 | ×0 | A section's cards: brainstorm cards, then fast-lane cards; Landed mixes both by landing time, newest first, untimed… | `src/frontend/features/pi/FactorySidebar.tsx:151-158` |

<a id="interface-FactorySidebar"></a>

**`FactorySidebar`** · `src/frontend/features/pi/FactorySidebar.tsx:169-232` · function · ×1 files · ×1 uses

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

<a id="interface-FactoryBrainstorm"></a>

**`FactoryBrainstorm`** · `src/frontend/features/pi/FactorySidebar.tsx:336-522` · function · ×0 files · ×0 uses

```tsx
export function FactoryBrainstorm({ brainstormRef, origin, scrollerRef, shownOwnerIds = null }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  scrollerRef: RefObject<HTMLDivElement | null>
  /** The list shows only what these sessions own; null: everything. */
  shownOwnerIds?: ReadonlySet<string> | null
})
```

The read error, the Decide inbox and the brainstorm's groups of cards, or the open document with the way back in their place.
`scrollerRef` is the panel's scrolling element, whose position the way to a document and back saves and restores.

<a id="interface-FactoryPanelContent"></a>

**`FactoryPanelContent`** · `src/frontend/features/pi/FactorySidebar.tsx:80` · type · ×0 files · ×0 uses

```tsx
export type FactoryPanelContent
```

What the factory panel shows of the session's factory.

<a id="interface-PlanGroup"></a>

**`PlanGroup`** · `src/frontend/features/pi/FactorySidebar.tsx:92` · type · ×0 files · ×0 uses

```tsx
export type PlanGroup
```

<a id="interface-isPlanGroupOpenAtFirst"></a>

**`isPlanGroupOpenAtFirst`** · `src/frontend/features/pi/FactorySidebar.tsx:118-122` · function · ×0 files · ×0 uses

```tsx
export function isPlanGroupOpenAtFirst(group: PlanGroup, cardCount: number): boolean
```

Whether a group the owner has not toggled shows open: Building always, Planning when it has cards, Landed never.

<a id="interface-listedCards"></a>

**`listedCards`** · `src/frontend/features/pi/FactorySidebar.tsx:151-158` · function · ×0 files · ×0 uses

```tsx
export function listedCards({ section, fastLaneCards }: ListedSection): ListedCard[]
```

A section's cards: brainstorm cards, then fast-lane cards; Landed mixes both by landing time, newest first, untimed last.
