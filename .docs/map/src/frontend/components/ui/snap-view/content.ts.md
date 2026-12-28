# `src/frontend/components/ui/snap-view/content.ts`

Overviews at the left, content at the right: what is picked in an overview (a tool of the sidebar) opens in the side…

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](sidebarTools.ts.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/factory/snapAgentView.tsx`](../../../features/factory/snapAgentView.tsx.md)
- [`src/frontend/features/memory/snapMemoryView.tsx`](../../../features/memory/snapMemoryView.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../../features/pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](../../../features/pi/factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../../features/pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](../../../features/pi/findings/snapFindingsView.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](../../../features/pi/frontThread.ts.md)
- [`src/frontend/features/schedules/snapScheduleView.tsx`](../../../features/schedules/snapScheduleView.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../../features/zettelkasten/snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`showContent`](#interface-showContent) | function | ×7 | ×11 | Show `path` of `kind` beside the tab in front, in place of what an overview opened there before. Returns the view's id. | `src/frontend/components/ui/snap-view/content.ts:16-18` |
| [`useIsContentShown`](#interface-useIsContentShown) | function | ×7 | ×7 | Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel,… | `src/frontend/components/ui/snap-view/content.ts:49-58` |
| [`useShownContent`](#interface-useShownContent) | function | ×4 | ×4 | The `path` of `kind` last opened beside the tab in front or in a window, null without one. | `src/frontend/components/ui/snap-view/content.ts:21-24` |
| [`frontTab`](#interface-frontTab) | constant | ×2 | ×2 | Id of the tab in front, null before there is one. | `src/frontend/components/ui/snap-view/content.ts:13` |
| [`useFrontContent`](#interface-useFrontContent) | function | ×1 | ×1 | Of several `kinds` one overview opens: the view on screen that came to the front last, null without one. | `src/frontend/components/ui/snap-view/content.ts:30-37` |
| [`useReportCovered`](#interface-useReportCovered) | function | ×1 | ×1 | The side panel tells whether it covers the view `id` docked in it. | `src/frontend/components/ui/snap-view/content.ts:40-46` |

<a id="interface-showContent"></a>

**`showContent`** · `src/frontend/components/ui/snap-view/content.ts:16-18` · function · ×7 files · ×11 uses

```ts
export function showContent({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">): string
```

Show `path` of `kind` beside the tab in front, in place of what an overview opened there before. Returns the view's id.

<a id="interface-useIsContentShown"></a>

**`useIsContentShown`** · `src/frontend/components/ui/snap-view/content.ts:49-58` · function · ×7 files · ×7 uses

```ts
export function useIsContentShown(id: string): boolean
```

Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel, where it need not refresh.

<a id="interface-useShownContent"></a>

**`useShownContent`** · `src/frontend/components/ui/snap-view/content.ts:21-24` · function · ×4 files · ×4 uses

```ts
export function useShownContent({ kind }: Pick<SnapViewKind, "kind">): string | null
```

The `path` of `kind` last opened beside the tab in front or in a window, null without one.

<a id="interface-frontTab"></a>

**`frontTab`** · `src/frontend/components/ui/snap-view/content.ts:13` · constant · ×2 files · ×2 uses

```ts
export const frontTab
```

Id of the tab in front, null before there is one.

<a id="interface-useFrontContent"></a>

**`useFrontContent`** · `src/frontend/components/ui/snap-view/content.ts:30-37` · function · ×1 files · ×1 uses

```ts
export function useFrontContent(kinds: readonly string[]): OpenView | null
```

Of several `kinds` one overview opens: the view on screen that came to the front last, null without one.

<a id="interface-useReportCovered"></a>

**`useReportCovered`** · `src/frontend/components/ui/snap-view/content.ts:40-46` · function · ×1 files · ×1 uses

```ts
export function useReportCovered(id: string, isCovered: boolean)
```

The side panel tells whether it covers the view `id` docked in it.
