# `src/frontend/components/ui/snap-view/content.ts`

Opens an entry picked in an overview beside the front tab and tells which views are on screen.

Consumes:
- The open views registry

Provides:
- Showing content beside the front tab, the path shown there, the front view of some kinds and whether a view can be seen

Invariants:
- The app sets the front tab store

State:
- The front tab's id and the views covered in a side panel, in stores

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/snap-view/ModeKeys.tsx`](ModeKeys.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](sidebarTools.ts.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/factory/snapAgentView.tsx`](../../../features/factory/snapAgentView.tsx.md)
- [`src/frontend/features/memory/snapMemoryView.tsx`](../../../features/memory/snapMemoryView.tsx.md)
- [`src/frontend/features/pi/factory/FactoryCompanion.tsx`](../../../features/pi/factory/FactoryCompanion.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../../features/pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](../../../features/pi/factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../../features/pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](../../../features/pi/findings/snapFindingsView.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](../../../features/pi/frontThread.ts.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](../../../features/pi/repo-map/snapRepoMapView.tsx.md)
- [`src/frontend/features/pi/session-page/OpenDecisions.tsx`](../../../features/pi/session-page/OpenDecisions.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../../../features/pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/snapSessionLog.tsx`](../../../features/pi/session-page/snapSessionLog.tsx.md)
- [`src/frontend/features/schedules/snapScheduleView.tsx`](../../../features/schedules/snapScheduleView.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../../features/zettelkasten/snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`showContent`](#interface-showContent) | function | ×12 | ×14 | Show `path` of `kind` beside the tab in front, in place of what an overview opened there before, or as a window without… | `src/frontend/components/ui/snap-view/content.ts:17-19` |
| [`useIsContentShown`](#interface-useIsContentShown) | function | ×9 | ×11 | Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel. | `src/frontend/components/ui/snap-view/content.ts:63-72` |
| [`frontTab`](#interface-frontTab) | constant | ×7 | ×12 | Id of the tab in front, null before there is one; set by the app. | `src/frontend/components/ui/snap-view/content.ts:11` |
| [`useShownContent`](#interface-useShownContent) | function | ×5 | ×5 | The `path` of `kind` last opened beside the tab in front or in a window, null without one. | `src/frontend/components/ui/snap-view/content.ts:29-32` |
| [`stepOutOfTab`](#interface-stepOutOfTab) | constant | ×3 | ×4 | One step out of what the tab in front shows, null when it shows its chat alone. Escape takes it once no mode is open. | `src/frontend/components/ui/snap-view/content.ts:14` |
| [`isContentInSight`](#interface-isContentInSight) | function | ×1 | ×1 | Whether a view of `kind` can be seen beside the tab in front. | `src/frontend/components/ui/snap-view/content.ts:57-60` |
| [`showStage`](#interface-showStage) | function | ×1 | ×3 | Show `path` of `kind` in the middle of the tab in front, over its chat, or as a window without a tab. | `src/frontend/components/ui/snap-view/content.ts:22-26` |
| [`useFrontContent`](#interface-useFrontContent) | function | ×1 | ×1 | The view of one of `kinds` that came to the front last, one on screen before a covered one; null without any. | `src/frontend/components/ui/snap-view/content.ts:38-45` |
| [`useReportCovered`](#interface-useReportCovered) | function | ×1 | ×1 | Reports from a side panel whether something covers the view `id` docked in it. | `src/frontend/components/ui/snap-view/content.ts:48-54` |

<a id="interface-showContent"></a>

**`showContent`** · `src/frontend/components/ui/snap-view/content.ts:17-19` · function · ×12 files · ×14 uses

```ts
export function showContent({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">): string
```

Show `path` of `kind` beside the tab in front, in place of what an overview opened there before, or as a window without a tab. Returns the view's id.

<a id="interface-useIsContentShown"></a>

**`useIsContentShown`** · `src/frontend/components/ui/snap-view/content.ts:63-72` · function · ×9 files · ×11 uses

```ts
export function useIsContentShown(id: string): boolean
```

Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel.

<a id="interface-frontTab"></a>

**`frontTab`** · `src/frontend/components/ui/snap-view/content.ts:11` · constant · ×7 files · ×12 uses

```ts
export const frontTab
```

Id of the tab in front, null before there is one; set by the app.

<a id="interface-useShownContent"></a>

**`useShownContent`** · `src/frontend/components/ui/snap-view/content.ts:29-32` · function · ×5 files · ×5 uses

```ts
export function useShownContent({ kind }: Pick<SnapViewKind, "kind">): string | null
```

The `path` of `kind` last opened beside the tab in front or in a window, null without one.

<a id="interface-stepOutOfTab"></a>

**`stepOutOfTab`** · `src/frontend/components/ui/snap-view/content.ts:14` · constant · ×3 files · ×4 uses

```ts
export const stepOutOfTab
```

One step out of what the tab in front shows, null when it shows its chat alone. Escape takes it once no mode is open.

<a id="interface-isContentInSight"></a>

**`isContentInSight`** · `src/frontend/components/ui/snap-view/content.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function isContentInSight({ kind }: SnapViewKind): boolean
```

Whether a view of `kind` can be seen beside the tab in front.

<a id="interface-showStage"></a>

**`showStage`** · `src/frontend/components/ui/snap-view/content.ts:22-26` · function · ×1 files · ×3 uses

```ts
export function showStage({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">)
```

Show `path` of `kind` in the middle of the tab in front, over its chat, or as a window without a tab.

<a id="interface-useFrontContent"></a>

**`useFrontContent`** · `src/frontend/components/ui/snap-view/content.ts:38-45` · function · ×1 files · ×1 uses

```ts
export function useFrontContent(kinds: readonly string[]): OpenView | null
```

The view of one of `kinds` that came to the front last, one on screen before a covered one; null without any.

<a id="interface-useReportCovered"></a>

**`useReportCovered`** · `src/frontend/components/ui/snap-view/content.ts:48-54` · function · ×1 files · ×1 uses

```ts
export function useReportCovered(id: string, isCovered: boolean)
```

Reports from a side panel whether something covers the view `id` docked in it.
