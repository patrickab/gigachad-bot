# `src/frontend/components/ui/columnResize.tsx`

Lets the user drag the chat column's width by the side edges of its cards and remembers it.

Consumes:
- Browser storage under the chat column's device setting key
- The app's captured pointer drag, so a release over an embedded page ends the drag

Provides:
- One chat column width shared by every chat and agent session
- Drag strips for a box's side edges

Invariants:
- The dragged strip must lie inside a `[data-chat-column]` element: that element is measured and its parent bounds the width
- The column is centered: a side drag changes the width by twice the pointer's distance

State:
- Width in localStorage, written on every pointer move; a value below the minimum counts as unset

Facts:
- The column's default width is also its minimum, so it can only be widened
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
| [`ResizeEdges`](#interface-ResizeEdges) | function | ×2 | ×2 | Drag strips on the side edges of the closest `relative` element, none without `onResizeStart`. | `src/frontend/components/ui/columnResize.tsx:46-56` |
| [`ResizeStart`](#interface-ResizeStart) | type | ×2 | ×2 |  | `src/frontend/components/ui/columnResize.tsx:12` |
| [`useColumnWidth`](#interface-useColumnWidth) | function | ×2 | ×2 | The width shared by every `[data-chat-column]` box, at most that of its parent. `startResize` goes on an edge's… | `src/frontend/components/ui/columnResize.tsx:18-43` |

<a id="interface-ResizeEdges"></a>

**`ResizeEdges`** · `src/frontend/components/ui/columnResize.tsx:46-56` · function · ×2 files · ×2 uses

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

**`useColumnWidth`** · `src/frontend/components/ui/columnResize.tsx:18-43` · function · ×2 files · ×2 uses

```tsx
export function useColumnWidth(): { width: number; startResize: ResizeStart }
```

The width shared by every `[data-chat-column]` box, at most that of its parent.
`startResize` goes on an edge's `onPointerDown`; both sides move equally.
