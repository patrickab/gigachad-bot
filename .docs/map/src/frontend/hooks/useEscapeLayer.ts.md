# `src/frontend/hooks/useEscapeLayer.ts`

React hooks that give the Escape key to the innermost open modal, form, panel or overlay only

Modals, forms and panels can be open inside each other. Each registers as a layer when it activates, and Escape closes only the most recent one while nothing underneath sees the key. A box or menu that handles Escape with its own key handlers, such as a diagram with its details panel, registers a layer that only keeps the key from what lies beneath.

Consumes:
- Whether the surrounding workspace tab is the active one

Provides:
- At most one layer handles an Escape press, and layers below it never see it
- A layer bound to a box counts only for a key pressed inside that box, and leaves the event to the elements there
- A menu made of several boxes closes on an Escape pressed outside them and leaves one pressed inside to their key handlers

Invariants:
- The listener sits on the window in the capture phase, ahead of document and React handlers
- Layers of a hidden tab are skipped but keep their place: a child's effects run before its parent's, so registering them anew would put the parent's layer on top
- A menu registers its pass-through layer after its closing layer, so the former lies on top

State:
- A module-level stack of active layers shared by the whole page, the innermost last

Facts:
- Escape is left alone while an element that takes every key (marked `data-owns-keys`, such as a terminal) has focus or an input method is composing
- Turning a layer off and on moves it to the top of the stack
- A box is judged by the DOM: a key pressed in a panel portaled out of it goes to the layers beneath

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/KeyScope.tsx`](../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../contexts/TabContext.tsx.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/diagram/DiagramDetails.tsx`](../components/diagram/DiagramDetails.tsx.md)
- [`src/frontend/components/diagram/PictureFrame.tsx`](../components/diagram/PictureFrame.tsx.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/FindBar.tsx`](../components/ui/FindBar.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../components/ui/PillPopover.tsx.md)
- [`src/frontend/components/ui/SelectionCard.tsx`](../components/ui/SelectionCard.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../components/ui/StyledSelect.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../features/conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/conversation/composer/CompletionMenu.tsx`](../features/conversation/composer/CompletionMenu.tsx.md)
- [`src/frontend/features/editor/DocumentEditor.tsx`](../features/editor/DocumentEditor.tsx.md)
- [`src/frontend/features/editor/EditorSidebar.tsx`](../features/editor/EditorSidebar.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](../features/editor/OCRPanel.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts`](../features/editor/architecture/useRemoveFromViewOffer.ts.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](../features/editor/architecture/useSurfaceDrawing.ts.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](../features/editor/canvas/CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](../features/editor/canvas/CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../features/editor/canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramControls.tsx`](../features/editor/canvas/diagram/DiagramControls.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](../features/editor/diff/ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/memory/EditableText.tsx`](../features/memory/EditableText.tsx.md)
- [`src/frontend/features/memory/MemoryLibrary.tsx`](../features/memory/MemoryLibrary.tsx.md)
- [`src/frontend/features/mobile/thread/ShownView.tsx`](../features/mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../features/mobile/ui.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](../features/pi/ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/session-page/useOverviewOnEntry.ts`](../features/pi/session-page/useOverviewOnEntry.ts.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../features/settings/PromptEditor.tsx.md)
- [`src/frontend/features/settings/useModelSettings.tsx`](../features/settings/useModelSettings.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useEscapeLayer`](#interface-useEscapeLayer) | function | ×39 | ×41 | Give Escape to `onEscape` while `active` and its tab is the active one: the most recently activated layer wins, and… | `src/frontend/hooks/useEscapeLayer.ts:56-58` |
| [`useMenuEscapeLayer`](#interface-useMenuEscapeLayer) | function | ×2 | ×2 | `useEscapeLayer` for a menu made of `boxes`: an Escape pressed inside one of them is left to the key handlers there. | `src/frontend/hooks/useEscapeLayer.ts:68-72` |
| [`useEscapeWithin`](#interface-useEscapeWithin) | function | ×1 | ×1 | Keep an Escape pressed inside `boxRef` from the layers beneath while `active`, and leave it to the key handlers in the… | `src/frontend/hooks/useEscapeLayer.ts:63-65` |

<a id="interface-useEscapeLayer"></a>

**`useEscapeLayer`** · `src/frontend/hooks/useEscapeLayer.ts:56-58` · function · ×39 files · ×41 uses

```ts
export function useEscapeLayer(onEscape: () => void, active = true)
```

Give Escape to `onEscape` while `active` and its tab is the active one: the most recently activated layer wins, and nothing underneath sees the key.

<a id="interface-useMenuEscapeLayer"></a>

**`useMenuEscapeLayer`** · `src/frontend/hooks/useEscapeLayer.ts:68-72` · function · ×2 files · ×2 uses

```ts
export function useMenuEscapeLayer(boxes: RefObject<HTMLElement | null>[], onEscape: () => void, active: boolean)
```

`useEscapeLayer` for a menu made of `boxes`: an Escape pressed inside one of them is left to the key handlers there.

<a id="interface-useEscapeWithin"></a>

**`useEscapeWithin`** · `src/frontend/hooks/useEscapeLayer.ts:63-65` · function · ×1 files · ×1 uses

```ts
export function useEscapeWithin(boxRef: RefObject<HTMLElement | null>, active: boolean)
```

Keep an Escape pressed inside `boxRef` from the layers beneath while `active`, and leave it to the key handlers in the box.
