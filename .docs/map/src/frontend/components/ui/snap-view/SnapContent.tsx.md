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

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/ErrorBoundary.tsx`](../ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../../../features/workbench/WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SnapSlot`](#interface-SnapSlot) | function | ×4 | ×5 | Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that… | `src/frontend/components/ui/snap-view/SnapContent.tsx:51-68` |
| [`SnapControls`](#interface-SnapControls) | function | ×2 | ×2 | Where a frame's bar shows the controls of view `id`. | `src/frontend/components/ui/snap-view/SnapContent.tsx:124-136` |
| [`InSnapBar`](#interface-InSnapBar) | function | ×1 | ×2 | Renders `children` into the bar of the frame view `id` lies in, nothing while it has none. | `src/frontend/components/ui/snap-view/SnapContent.tsx:139-142` |
| [`OwnSnapContent`](#interface-OwnSnapContent) | function | ×1 | ×2 | Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it… | `src/frontend/components/ui/snap-view/SnapContent.tsx:96-118` |
| [`SnapContentLayer`](#interface-SnapContentLayer) | function | ×1 | ×1 | The content of every open view. Rendered once, inside the providers the views need. | `src/frontend/components/ui/snap-view/SnapContent.tsx:145-154` |

<a id="interface-SnapSlot"></a>

**`SnapSlot`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:51-68` · function · ×4 files · ×5 uses

```tsx
export function SnapSlot({ id, isFront = false, className }: { id: string; isFront?: boolean; className?: string })
```

Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that one goes, the next takes over.

<a id="interface-SnapControls"></a>

**`SnapControls`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:124-136` · function · ×2 files · ×2 uses

```tsx
export function SnapControls({ id }: { id: string })
```

Where a frame's bar shows the controls of view `id`.

<a id="interface-InSnapBar"></a>

**`InSnapBar`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:139-142` · function · ×1 files · ×2 uses

```tsx
export function InSnapBar({ id, children }: { id: string; children: ReactNode })
```

Renders `children` into the bar of the frame view `id` lies in, nothing while it has none.

<a id="interface-OwnSnapContent"></a>

**`OwnSnapContent`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:96-118` · function · ×1 files · ×2 uses

```tsx
export function OwnSnapContent({ id, isInFrame, children }: { id: string; isInFrame: boolean; children: ReactNode })
```

Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it shows.

- The tab renders a `SnapSlot` for it too, which shows it while no frame does
- `isInFrame` tells whether one does: only then it is a box with its own keys

<a id="interface-SnapContentLayer"></a>

**`SnapContentLayer`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:145-154` · function · ×1 files · ×1 uses

```tsx
export function SnapContentLayer()
```

The content of every open view. Rendered once, inside the providers the views need.
