# `src/frontend/features/editor/AssistedConsoleEditor.tsx`

Plain code editor with inline AI edits: Ctrl+I on a selection opens an edit panel between the lines.

The browser text editor used where Neovim is not: by the text document editor when Neovim is off, and by the OCR panel. It adds the AI edit step to the bare code editor; without a model it is plain editing.

Consumes:
- The bare code editor's content-high mode and its one rendered `.line` element per text line, to find the selection's first line
- The inline edit panel, which streams the replacement text from the model

Provides:
- Replaces exactly the selected range with the model's text once the user applies it
- Children render inside the editor frame, before the editor, for floating controls

Invariants:
- The selection's offsets are applied to the value as it is on apply: a value the parent changes while the panel is open puts the replacement in the wrong place
- Opening the panel scrolls in a layout effect, before the panel focuses its input: the browser would otherwise centre the input and push a tall selection out of view

State:
- The open inline edit request (text, offsets, scroll position), local to the component

Facts:
- While the panel is open the text is two read-only editors, above and below it, so the text cannot be typed into until it closes
- Both parts take their height from their text: the frame's scrollbar can rewrap it, so a pixel position from before the split does not hold
- A selection that ends with a newline ends on the line of that newline, not on the next one
- A parent drops an open inline edit by remounting the component with a new key

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/ConsoleEditor.tsx`](ConsoleEditor.tsx.md)
- [`src/frontend/features/editor/EditorSidebar.tsx`](EditorSidebar.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/OCRPanel.tsx`](OCRPanel.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssistedConsoleEditor`](#interface-AssistedConsoleEditor) | function | ×2 | ×3 | `ConsoleEditor` plus Ctrl+I inline AI edit: the value splits after the selection's line around an edit panel. | `src/frontend/features/editor/AssistedConsoleEditor.tsx:21-57` |

<a id="interface-AssistedConsoleEditor"></a>

**`AssistedConsoleEditor`** · `src/frontend/features/editor/AssistedConsoleEditor.tsx:21-57` · function · ×2 files · ×3 uses

```tsx
export function AssistedConsoleEditor({ value, onChange, language, model, placeholder, className, children }: AssistedConsoleEditorProps)
```

`ConsoleEditor` plus Ctrl+I inline AI edit: the value splits after the selection's line around an edit panel.
