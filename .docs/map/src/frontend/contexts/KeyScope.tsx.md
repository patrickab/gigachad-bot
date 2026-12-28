# `src/frontend/contexts/KeyScope.tsx`

Boxes beside the app, such as a canvas window over it, whose keys are their own, portalled menus and dialogs included.…

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imported by

- [`src/frontend/components/diagram/DiagramSurface.tsx`](../components/diagram/DiagramSurface.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](../components/ui/snap-view/SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](../features/editor/OCRPanel.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](../features/editor/architecture/useNodeClipboard.ts.md)
- [`src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts`](../features/editor/architecture/useRemoveFromViewOffer.ts.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../features/pi/searchFocus.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../hooks/usePlainKeys.ts.md)
- [`src/frontend/hooks/useUndoRedoKeys.ts`](../hooks/useUndoRedoKeys.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useIsOwnKeyTarget`](#interface-useIsOwnKeyTarget) | function | ×11 | ×11 | Tells whether a press on `target` belongs to the box around the calling component, or to the app outside every box. | `src/frontend/contexts/KeyScope.tsx:38-41` |
| [`keyScopeOf`](#interface-keyScopeOf) | function | ×2 | ×2 | The box a key or press on `target` belongs to, null for the app itself. | `src/frontend/contexts/KeyScope.tsx:29-35` |
| [`useKeyScope`](#interface-useKeyScope) | constant | ×2 | ×2 | The box around a component, null for the app itself. | `src/frontend/contexts/KeyScope.tsx:10` |
| [`KeyScope`](#interface-KeyScope) | function | ×1 | ×4 |  | `src/frontend/contexts/KeyScope.tsx:55-81` |
| [`KeyScopeHandle`](#interface-KeyScopeHandle) | function | ×1 | ×2 | A part of the box `name` that lies elsewhere on the page, such as the bar of a window. | `src/frontend/contexts/KeyScope.tsx:44-53` |

<a id="interface-useIsOwnKeyTarget"></a>

**`useIsOwnKeyTarget`** · `src/frontend/contexts/KeyScope.tsx:38-41` · function · ×11 files · ×11 uses

```tsx
export function useIsOwnKeyTarget(): (target: EventTarget | null) => boolean
```

Tells whether a press on `target` belongs to the box around the calling component, or to the app outside every box.

<a id="interface-keyScopeOf"></a>

**`keyScopeOf`** · `src/frontend/contexts/KeyScope.tsx:29-35` · function · ×2 files · ×2 uses

```tsx
export function keyScopeOf(target: EventTarget | null): Element | null
```

The box a key or press on `target` belongs to, null for the app itself.

<a id="interface-useKeyScope"></a>

**`useKeyScope`** · `src/frontend/contexts/KeyScope.tsx:10` · constant · ×2 files · ×2 uses

```tsx
export const useKeyScope
```

The box around a component, null for the app itself.

<a id="interface-KeyScope"></a>

**`KeyScope`** · `src/frontend/contexts/KeyScope.tsx:55-81` · function · ×1 files · ×4 uses

```tsx
export function KeyScope({ name = "", hasOwnKeys = true, onPointerDownCapture, onFocusCapture, ...props }: ComponentProps<"div"> & { name?: string; hasOwnKeys?: boolean })
```

<a id="interface-KeyScopeHandle"></a>

**`KeyScopeHandle`** · `src/frontend/contexts/KeyScope.tsx:44-53` · function · ×1 files · ×2 uses

```tsx
export function KeyScopeHandle({ name, ...props }: ComponentProps<"div"> & { name: string })
```

A part of the box `name` that lies elsewhere on the page, such as the bar of a window.
