# `src/frontend/features/learn/LearnSidebar.tsx`

The sidebar's learn section: LearnHarness sessions filtered, searched and labelled by state.

## Directory

- [`src/frontend/features/learn/`](../learn.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/components/ui/file-tree/useInlineRename.ts`](../../components/ui/file-tree/useInlineRename.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/learn/LearnProvider.tsx`](LearnProvider.tsx.md)
- [`src/frontend/features/learn/items.ts`](items.ts.md)
- [`src/frontend/features/learn/useLearnPanels.ts`](useLearnPanels.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/download.ts`](../../lib/download.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/learn-protocol.ts`](../../packages/chat-ui/src/learn-protocol.ts.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](../navigation/Sidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnSection`](#interface-LearnSection) | function | ×1 | ×1 | The sidebar's Learn section. | `src/frontend/features/learn/LearnSidebar.tsx:330-357` |
| [`useLearnSidebar`](#interface-useLearnSidebar) | function | ×1 | ×1 | The learn parts of the sidebar, LearnHarness's own sidebar and title bar being hidden in the frame. | `src/frontend/features/learn/LearnSidebar.tsx:158-314` |
| [`LearnFilterState`](#interface-LearnFilterState) | interface | ×0 | ×0 | The title filter: its query, kind and the walked match Enter opens. | `src/frontend/features/learn/LearnSidebar.tsx:106-115` |
| [`LearnKindFilter`](#interface-LearnKindFilter) | type | ×0 | ×0 | LearnHarness's sidebar kind filter, kept across reloads like upstream's (`lh:session-kind-filter`). | `src/frontend/features/learn/LearnSidebar.tsx:31` |
| [`LearnSectionState`](#interface-LearnSectionState) | interface | ×0 | ×0 | What the Learn section shows and does. | `src/frontend/features/learn/LearnSidebar.tsx:118-133` |
| [`LearnSidebar`](#interface-LearnSidebar) | interface | ×0 | ×0 |  | `src/frontend/features/learn/LearnSidebar.tsx:135-139` |
| [`LearnSidebarFrame`](#interface-LearnSidebarFrame) | interface | ×0 | ×0 | The shell sidebar the learn section sits in: LearnHarness's ⌘B toggles it, ⌘⇧F opens it on the filter. | `src/frontend/features/learn/LearnSidebar.tsx:142-145` |
| [`filterSessions`](#interface-filterSessions) | function | ×0 | ×0 | `sessions` matching `query` and `kind`, best match first (ties keep the list's order, most recent first). | `src/frontend/features/learn/LearnSidebar.tsx:96-103` |
| [`sessionChip`](#interface-sessionChip) | function | ×0 | ×0 | The chip LearnHarness's hidden chrome showed for a session: its sidebar row's state (with how long it waits), else its… | `src/frontend/features/learn/LearnSidebar.tsx:69-77` |
| [`sinceLabel`](#interface-sinceLabel) | function | ×0 | ×0 | How long ago `iso` was, compact: "now", "5m", "3h", "2d", then the date. | `src/frontend/features/learn/LearnSidebar.tsx:60-63` |
| [`titleScore`](#interface-titleScore) | function | ×0 | ×0 | LearnHarness's session search ranking (`fuzzyScore`): every space-separated token must occur in the title, an exact… | `src/frontend/features/learn/LearnSidebar.tsx:83-93` |

<a id="interface-LearnSection"></a>

**`LearnSection`** · `src/frontend/features/learn/LearnSidebar.tsx:330-357` · function · ×1 files · ×1 uses

```tsx
export function LearnSection({ section }: { section: LearnSectionState })
```

The sidebar's Learn section.

<a id="interface-useLearnSidebar"></a>

**`useLearnSidebar`** · `src/frontend/features/learn/LearnSidebar.tsx:158-314` · function · ×1 files · ×1 uses

```tsx
export function useLearnSidebar({ open, projects, sidebar }: {
  open: OpenItem
  projects: readonly { slug: string; name: string }[]
  sidebar: LearnSidebarFrame
}): LearnSidebar
```

The learn parts of the sidebar, LearnHarness's own sidebar and title bar being hidden in the frame.

- Session rows open in the current tab and show the hidden chrome's chip: the row's state ("waiting 5m"), else the
  title bar's practice tag or phase. They rename in place on double-click, their pencil or F2 (also pressed in the frame), delete
  with undo (Knowledge stays), and their menu holds the rest: upstream's Plan popup, coverage with "Extract now",
  Markdown export, delete with the graph traces
- The Learn section starts teaching and practice sessions, opens the knowledge graph and LearnHarness's settings,
  filters by title (LearnHarness's ranking, its Teaching/Practice/All filter, ⌘⇧F in the frame) over every session,
  and lists the frame's background agents, whose details, costs and stop buttons are upstream's own section

<a id="interface-LearnFilterState"></a>

**`LearnFilterState`** · `src/frontend/features/learn/LearnSidebar.tsx:106-115` · interface · ×0 files · ×0 uses

```tsx
export interface LearnFilterState
```

The title filter: its query, kind and the walked match Enter opens.

<a id="interface-LearnKindFilter"></a>

**`LearnKindFilter`** · `src/frontend/features/learn/LearnSidebar.tsx:31` · type · ×0 files · ×0 uses

```tsx
export type LearnKindFilter
```

LearnHarness's sidebar kind filter, kept across reloads like upstream's (`lh:session-kind-filter`).

<a id="interface-LearnSectionState"></a>

**`LearnSectionState`** · `src/frontend/features/learn/LearnSidebar.tsx:118-133` · interface · ×0 files · ×0 uses

```tsx
export interface LearnSectionState
```

What the Learn section shows and does.

<a id="interface-LearnSidebar"></a>

**`LearnSidebar`** · `src/frontend/features/learn/LearnSidebar.tsx:135-139` · interface · ×0 files · ×0 uses

```tsx
export interface LearnSidebar
```

<a id="interface-LearnSidebarFrame"></a>

**`LearnSidebarFrame`** · `src/frontend/features/learn/LearnSidebar.tsx:142-145` · interface · ×0 files · ×0 uses

```tsx
export interface LearnSidebarFrame
```

The shell sidebar the learn section sits in: LearnHarness's ⌘B toggles it, ⌘⇧F opens it on the filter.

<a id="interface-filterSessions"></a>

**`filterSessions`** · `src/frontend/features/learn/LearnSidebar.tsx:96-103` · function · ×0 files · ×0 uses

```tsx
export function filterSessions(sessions: readonly LearnSession[], query: string, kind: LearnKindFilter): LearnSession[]
```

`sessions` matching `query` and `kind`, best match first (ties keep the list's order, most recent first).

<a id="interface-sessionChip"></a>

**`sessionChip`** · `src/frontend/features/learn/LearnSidebar.tsx:69-77` · function · ×0 files · ×0 uses

```tsx
export function sessionChip(session: LearnSession, meta: SessionMeta | undefined, now: number = Date.now()): string | null
```

The chip LearnHarness's hidden chrome showed for a session: its sidebar row's state (with how long it waits), else its
title bar's "practice" tag or phase. The frame's `meta` is fresher than the list.

<a id="interface-sinceLabel"></a>

**`sinceLabel`** · `src/frontend/features/learn/LearnSidebar.tsx:60-63` · function · ×0 files · ×0 uses

```tsx
export function sinceLabel(iso: string, now: number = Date.now()): string
```

How long ago `iso` was, compact: "now", "5m", "3h", "2d", then the date.

<a id="interface-titleScore"></a>

**`titleScore`** · `src/frontend/features/learn/LearnSidebar.tsx:83-93` · function · ×0 files · ×0 uses

```tsx
export function titleScore(query: string, title: string): number | null
```

LearnHarness's session search ranking (`fuzzyScore`): every space-separated token must occur in the title, an exact
title beats a prefix beats an early substring, the whole query verbatim adds a bonus. Null: no match.
