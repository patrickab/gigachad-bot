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
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](../../features/editor/diff/FileSection.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ResizeEdges`](#interface-ResizeEdges) | function | ×2 | ×2 | Drag strips on the side edges of the closest `relative` element, none without `onResizeStart`. | `src/frontend/components/ui/columnResize.tsx:64-74` |
| [`ResizeStart`](#interface-ResizeStart) | type | ×2 | ×2 |  | `src/frontend/components/ui/columnResize.tsx:12` |
| [`useColumnWidth`](#interface-useColumnWidth) | function | ×2 | ×2 | The width shared by every `[data-chat-column]` box. | `src/frontend/components/ui/columnResize.tsx:59-61` |
| [`CHAT_COLUMN_MAX_PX`](#interface-CHAT_COLUMN_MAX_PX) | constant | ×0 | ×0 | Default width of the chat column, also its narrowest. | `src/frontend/components/ui/columnResize.tsx:10` |
| [`ResizableWidth`](#interface-ResizableWidth) | interface | ×0 | ×0 |  | `src/frontend/components/ui/columnResize.tsx:14-20` |
| [`useResizableWidth`](#interface-useResizableWidth) | function | ×0 | ×0 | The width the user dragged for `box`, else its default. `startResize` goes on an edge's `onPointerDown`; both sides… | `src/frontend/components/ui/columnResize.tsx:23-49` |

<a id="interface-ResizeEdges"></a>

**`ResizeEdges`** · `src/frontend/components/ui/columnResize.tsx:64-74` · function · ×2 files · ×2 uses

```tsx
export function ResizeEdges({ onResizeStart }: { onResizeStart?: ResizeStart })
```

Drag strips on the side edges of the closest `relative` element, none without `onResizeStart`.

<a id="interface-ResizeStart"></a>

**`ResizeStart`** · `src/frontend/components/ui/columnResize.tsx:12` · type · ×2 files · ×2 uses

```tsx
export type ResizeStart
```

<a id="interface-useColumnWidth"></a>

**`useColumnWidth`** · `src/frontend/components/ui/columnResize.tsx:59-61` · function · ×2 files · ×2 uses

```tsx
export function useColumnWidth(): { width: number; startResize: ResizeStart }
```

The width shared by every `[data-chat-column]` box.

<a id="interface-CHAT_COLUMN_MAX_PX"></a>

**`CHAT_COLUMN_MAX_PX`** · `src/frontend/components/ui/columnResize.tsx:10` · constant · ×0 files · ×0 uses

```tsx
export const CHAT_COLUMN_MAX_PX
```

Default width of the chat column, also its narrowest.

<a id="interface-ResizableWidth"></a>

**`ResizableWidth`** · `src/frontend/components/ui/columnResize.tsx:14-20` · interface · ×0 files · ×0 uses

```tsx
export interface ResizableWidth
```

<a id="interface-useResizableWidth"></a>

**`useResizableWidth`** · `src/frontend/components/ui/columnResize.tsx:23-49` · function · ×0 files · ×0 uses

```tsx
export function useResizableWidth(box: ResizableWidth): { width: number; startResize: ResizeStart }
```

The width the user dragged for `box`, else its default. `startResize` goes on an edge's `onPointerDown`; both sides move equally.
