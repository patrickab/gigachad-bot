# `src/frontend/components/ui/snap-view/SnapContent.tsx`

Renders each open view's content once and moves it between window, side panel and sidebar without remounting.

Consumes:
- The open views and their kinds

Provides:
- Slots that show a view's content, and a place in the frame's bar for its controls

State:
- One host element per view and per-view owner counts, in module maps

Facts:
- A tab-owned content's host is removed one task after its last owner unmounts, so a strict-mode remount keeps it
- React events of a view's content bubble to this layer, not to its window, so the content raises the window itself on a press

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/ErrorBoundary.tsx`](../ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/Stage.tsx`](Stage.tsx.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/pi/projectThread.ts`](../../../features/pi/projectThread.ts.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../../../features/pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../../../features/workbench/WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SnapSlot`](#interface-SnapSlot) | function | ×6 | ×13 | Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that… | `src/frontend/components/ui/snap-view/SnapContent.tsx:51-68` |
| [`useOpenItem`](#interface-useOpenItem) | function | ×3 | ×3 | Shows an item in the tabs, for the content of a view. | `src/frontend/components/ui/snap-view/SnapContent.tsx:153-155` |
| [`OwnSnapContent`](#interface-OwnSnapContent) | function | ×2 | ×6 | Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it… | `src/frontend/components/ui/snap-view/SnapContent.tsx:99-121` |
| [`SnapControls`](#interface-SnapControls) | function | ×2 | ×2 | Where a frame's bar shows the controls of view `id`. | `src/frontend/components/ui/snap-view/SnapContent.tsx:126-138` |
| [`InSnapBar`](#interface-InSnapBar) | function | ×1 | ×2 | Renders `children` into the bar of the frame view `id` lies in, nothing while it has none. | `src/frontend/components/ui/snap-view/SnapContent.tsx:141-144` |
| [`OpenItemProvider`](#interface-OpenItemProvider) | constant | ×1 | ×2 | Lets `useOpenItem` work in views that fill a tab. | `src/frontend/components/ui/snap-view/SnapContent.tsx:150` |
| [`SnapContentLayer`](#interface-SnapContentLayer) | function | ×1 | ×1 | The content of every open view, and of a closed stage until it slid away. Render it once, inside the providers the… | `src/frontend/components/ui/snap-view/SnapContent.tsx:158-169` |

<a id="interface-SnapSlot"></a>

**`SnapSlot`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:51-68` · function · ×6 files · ×13 uses

```tsx
export function SnapSlot({ id, isFront = false, className }: { id: string; isFront?: boolean; className?: string })
```

Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that one goes, the next takes over.

<a id="interface-useOpenItem"></a>

**`useOpenItem`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:153-155` · function · ×3 files · ×3 uses

```tsx
export function useOpenItem(): (item: WorkspaceItem, inNewTab?: boolean) => void
```

Shows an item in the tabs, for the content of a view.

<a id="interface-OwnSnapContent"></a>

**`OwnSnapContent`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:99-121` · function · ×2 files · ×6 uses

```tsx
export function OwnSnapContent({ id, isInFrame, children }: { id: string; isInFrame: boolean; children: ReactNode })
```

Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it shows.
The tab also renders a `SnapSlot` for the time no frame shows it; `isInFrame` tells whether one does.

<a id="interface-SnapControls"></a>

**`SnapControls`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:126-138` · function · ×2 files · ×2 uses

```tsx
export function SnapControls({ id }: { id: string })
```

Where a frame's bar shows the controls of view `id`.

<a id="interface-InSnapBar"></a>

**`InSnapBar`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:141-144` · function · ×1 files · ×2 uses

```tsx
export function InSnapBar({ id, children }: { id: string; children: ReactNode })
```

Renders `children` into the bar of the frame view `id` lies in, nothing while it has none.

<a id="interface-OpenItemProvider"></a>

**`OpenItemProvider`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:150` · constant · ×1 files · ×2 uses

```tsx
export const OpenItemProvider
```

Lets `useOpenItem` work in views that fill a tab.

<a id="interface-SnapContentLayer"></a>

**`SnapContentLayer`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:158-169` · function · ×1 files · ×1 uses

```tsx
export function SnapContentLayer({ onOpenItem = openNothing }: { onOpenItem?: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

The content of every open view, and of a closed stage until it slid away. Render it once, inside the providers the views need.
