# `src/frontend/contexts/KeyScope.tsx`

Keeps keyboard shortcuts of floating boxes, such as canvas windows, apart from those of the app around them.

A key scope is a box beside the app whose keys are its own, with its portalled menus and dialogs. A listener on the window or document asks here whether a key or press belongs to its box before it changes anything.

Consumes:
- The DOM: which box was last pressed or focused, and whether that box is still visible

Provides:
- A target inside a box, or inside a handle that names it, belongs to that box
- A target that is the page itself belongs to the box pressed or focused last, while visible
- A target outside all boxes and handles belongs to the box focused last, else to the app; a press alone does not count there
- A box with `hasOwnKeys={false}` passes the outer scope through

Invariants:
- A window or document listener that changes something asks `useIsOwnKeyTarget`, or keys cross a box's edge

State:
- Module-wide variables hold the box used last and the box focused last

Facts:
- Each box registers its own capture listeners on `window`: one shared function would be registered once, and the first box to close would remove it for all
- The window's capture listeners clear the last box before React's handlers set it again, which also covers events from a box's portals
- Visibility includes opacity, because a collapsed side panel is only faded out

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imported by

- [`src/frontend/components/diagram/DiagramSurface.tsx`](../components/diagram/DiagramSurface.tsx.md)
- [`src/frontend/components/ui/snap-view/ModeKeys.tsx`](../components/ui/snap-view/ModeKeys.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](../components/ui/snap-view/SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](../components/ui/snap-view/SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/conversation/searchHits.tsx`](../features/conversation/searchHits.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](../features/editor/OCRPanel.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](../features/editor/architecture/useNodeClipboard.ts.md)
- [`src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts`](../features/editor/architecture/useRemoveFromViewOffer.ts.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../hooks/usePlainKeys.ts.md)
- [`src/frontend/hooks/useUndoRedoKeys.ts`](../hooks/useUndoRedoKeys.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useIsOwnKeyTarget`](#interface-useIsOwnKeyTarget) | function | ×11 | ×11 | Tells whether a press on `target` belongs to the box around the calling component, or to the app outside every box. | `src/frontend/contexts/KeyScope.tsx:38-41` |
| [`keyScopeOf`](#interface-keyScopeOf) | function | ×3 | ×3 | The box a key or press on `target` belongs to, null for the app itself. | `src/frontend/contexts/KeyScope.tsx:29-35` |
| [`KeyScope`](#interface-KeyScope) | function | ×2 | ×6 |  | `src/frontend/contexts/KeyScope.tsx:55-81` |
| [`KeyScopeHandle`](#interface-KeyScopeHandle) | function | ×2 | ×4 | A part of the box `name` that lies elsewhere on the page, such as the bar of a window. | `src/frontend/contexts/KeyScope.tsx:44-53` |
| [`useKeyScope`](#interface-useKeyScope) | constant | ×2 | ×2 | The box around a component, null for the app itself. | `src/frontend/contexts/KeyScope.tsx:10` |

<a id="interface-useIsOwnKeyTarget"></a>

**`useIsOwnKeyTarget`** · `src/frontend/contexts/KeyScope.tsx:38-41` · function · ×11 files · ×11 uses

```tsx
export function useIsOwnKeyTarget(): (target: EventTarget | null) => boolean
```

Tells whether a press on `target` belongs to the box around the calling component, or to the app outside every box.

<a id="interface-keyScopeOf"></a>

**`keyScopeOf`** · `src/frontend/contexts/KeyScope.tsx:29-35` · function · ×3 files · ×3 uses

```tsx
export function keyScopeOf(target: EventTarget | null): Element | null
```

The box a key or press on `target` belongs to, null for the app itself.

<a id="interface-KeyScope"></a>

**`KeyScope`** · `src/frontend/contexts/KeyScope.tsx:55-81` · function · ×2 files · ×6 uses

```tsx
export function KeyScope({ name = "", hasOwnKeys = true, onPointerDownCapture, onFocusCapture, ...props }: ComponentProps<"div"> & { name?: string; hasOwnKeys?: boolean })
```

<a id="interface-KeyScopeHandle"></a>

**`KeyScopeHandle`** · `src/frontend/contexts/KeyScope.tsx:44-53` · function · ×2 files · ×4 uses

```tsx
export function KeyScopeHandle({ name, ...props }: ComponentProps<"div"> & { name: string })
```

A part of the box `name` that lies elsewhere on the page, such as the bar of a window.

<a id="interface-useKeyScope"></a>

**`useKeyScope`** · `src/frontend/contexts/KeyScope.tsx:10` · constant · ×2 files · ×2 uses

```tsx
export const useKeyScope
```

The box around a component, null for the app itself.
