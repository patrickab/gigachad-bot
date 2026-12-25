# `src/frontend/components/ui/columnResize.tsx`

Lets the user drag the chat column's width by the side edges of its cards and remembers it.

Consumes:
- Browser storage under a key per box; the chat column's key is one of the app's device settings
- The app's captured pointer drag, so a release over an embedded page ends the drag

Provides:
- One chat column width shared by every chat and agent session
- Drag strips for a box's side edges

Invariants:
- The dragged strip must lie inside an element matching the box's selector: that element is measured
- The box is centered: a side drag changes the width by twice the pointer's distance

State:
- Width in localStorage, written on every pointer move; a value below the minimum counts as unset

Facts:
- The chat column's default width is also its minimum, so it can only be widened
- A drag starts with the primary button only and ends on release, cancel, lost capture or unmount of the hook's caller

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useStoredString.ts`](../../hooks/useStoredString.ts.md)
- [`src/frontend/lib/pointer.ts`](../../lib/pointer.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/features/conversation/ConversationColumn.tsx`](../../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/ConversationTurnCard.tsx`](../../features/conversation/ConversationTurnCard.tsx.md)
- [`src/frontend/features/editor/diff/BranchDiff.tsx`](../../features/editor/diff/BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](../../features/editor/diff/FileSection.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useColumnWidth`](#interface-useColumnWidth) | function | ×3 | ×3 | The chat column width, shared by every chat and Pi session: the `[data-chat-column]` box, never narrower than its… | `src/frontend/components/ui/columnResize.tsx:67-69` |
| [`ResizeEdges`](#interface-ResizeEdges) | function | ×2 | ×2 | Drag strips on a card's side edges, lit on hover like the sidebars' (`SidePanel`); the card's wrapper must be… | `src/frontend/components/ui/columnResize.tsx:72-82` |
| [`ResizeStart`](#interface-ResizeStart) | type | ×2 | ×2 |  | `src/frontend/components/ui/columnResize.tsx:13` |
| [`CHAT_COLUMN_MAX_PX`](#interface-CHAT_COLUMN_MAX_PX) | constant | ×0 | ×0 | Default chat column width, also the narrowest a dragged column gets. | `src/frontend/components/ui/columnResize.tsx:11` |
| [`ResizableWidth`](#interface-ResizableWidth) | interface | ×0 | ×0 | A centered box whose width the user drags, kept in localStorage. | `src/frontend/components/ui/columnResize.tsx:16-22` |
| [`useResizableWidth`](#interface-useResizableWidth) | function | ×0 | ×0 | The width the user dragged for `box`, kept in `localStorage` under `box.storageKey`. | `src/frontend/components/ui/columnResize.tsx:31-57` |

<a id="interface-useColumnWidth"></a>

**`useColumnWidth`** · `src/frontend/components/ui/columnResize.tsx:67-69` · function · ×3 files · ×3 uses

```tsx
export function useColumnWidth(): { width: number; startResize: ResizeStart }
```

The chat column width, shared by every chat and Pi session: the `[data-chat-column]` box, never narrower than its default.

<a id="interface-ResizeEdges"></a>

**`ResizeEdges`** · `src/frontend/components/ui/columnResize.tsx:72-82` · function · ×2 files · ×2 uses

```tsx
export function ResizeEdges({ onResizeStart }: { onResizeStart?: ResizeStart })
```

Drag strips on a card's side edges, lit on hover like the sidebars' (`SidePanel`); the card's wrapper must be `relative`.

<a id="interface-ResizeStart"></a>

**`ResizeStart`** · `src/frontend/components/ui/columnResize.tsx:13` · type · ×2 files · ×2 uses

```tsx
export type ResizeStart
```

<a id="interface-CHAT_COLUMN_MAX_PX"></a>

**`CHAT_COLUMN_MAX_PX`** · `src/frontend/components/ui/columnResize.tsx:11` · constant · ×0 files · ×0 uses

```tsx
export const CHAT_COLUMN_MAX_PX
```

Default chat column width, also the narrowest a dragged column gets.

<a id="interface-ResizableWidth"></a>

**`ResizableWidth`** · `src/frontend/components/ui/columnResize.tsx:16-22` · interface · ×0 files · ×0 uses

```tsx
export interface ResizableWidth
```

A centered box whose width the user drags, kept in localStorage.

<a id="interface-useResizableWidth"></a>

**`useResizableWidth`** · `src/frontend/components/ui/columnResize.tsx:31-57` · function · ×0 files · ×0 uses

```tsx
export function useResizableWidth(box: ResizableWidth): { width: number; startResize: ResizeStart }
```

The width the user dragged for `box`, kept in `localStorage` under `box.storageKey`.

- `width` is `defaultPx` until an edge is dragged, or when the stored value is below `minPx`
- `startResize` goes on an edge's `onPointerDown`: both sides move equally, within `minPx` and the box's parent width
- The box is the closest `boxSelector` of the dragged edge
