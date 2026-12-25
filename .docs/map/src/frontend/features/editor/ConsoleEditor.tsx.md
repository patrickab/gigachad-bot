# `src/frontend/features/editor/ConsoleEditor.tsx`

Bare browser code editor: a text field over a syntax-highlighted backdrop, with line numbers.

The lowest layer of the non-Neovim text editing. The visible text is the highlighted backdrop; the text field above it has transparent text: it takes the input and shows the caret and, while empty, the placeholder.

Consumes:
- The chat-ui package's highlighter and its list-key handling, the latter for Markdown only

Provides:
- Reports Ctrl/Cmd+I on a non-empty selection with its text, offsets and the pixel offset below its last line
- Line height and padding constants from which others compute pixel positions in the text

Invariants:
- Font, size, line height, padding and wrapping of backdrop and text field must be equal, else the caret drifts from the visible text
- The exported line height and padding must match the styles written in this file

Facts:
- Line numbers and pixel offsets count logical lines while the text soft-wraps, so a wrapped line shifts both against the text
- Backdrop and gutter do not scroll themselves: they copy the text field's scroll position
- Until highlighted HTML exists the raw value shows in the backdrop

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/editor/AssistedConsoleEditor.tsx`](AssistedConsoleEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConsoleEditor`](#interface-ConsoleEditor) | function | ×1 | ×3 | Code editor made of a transparent textarea over a Shiki-highlighted backdrop, with a line-number gutter. | `src/frontend/features/editor/ConsoleEditor.tsx:32-115` |
| [`InlineEditRequest`](#interface-InlineEditRequest) | interface | ×1 | ×1 | A Ctrl/Cmd+I selection: its text and offsets, and the pixel offset just below its last line. | `src/frontend/features/editor/ConsoleEditor.tsx:13-18` |
| [`LINE_HEIGHT_PX`](#interface-LINE_HEIGHT_PX) | constant | ×1 | ×1 |  | `src/frontend/features/editor/ConsoleEditor.tsx:7` |
| [`PADDING_PX`](#interface-PADDING_PX) | constant | ×1 | ×2 |  | `src/frontend/features/editor/ConsoleEditor.tsx:8` |

<a id="interface-ConsoleEditor"></a>

**`ConsoleEditor`** · `src/frontend/features/editor/ConsoleEditor.tsx:32-115` · function · ×1 files · ×3 uses

```tsx
export function ConsoleEditor({
  value,
  onChange,
  language,
  placeholder = "Waiting for output...",
  readOnly = false,
  startLineNumber = 1,
  onInlineEdit,
}: ConsoleEditorProps)
```

Code editor made of a transparent textarea over a Shiki-highlighted backdrop, with a line-number gutter.

<a id="interface-InlineEditRequest"></a>

**`InlineEditRequest`** · `src/frontend/features/editor/ConsoleEditor.tsx:13-18` · interface · ×1 files · ×1 uses

```tsx
export interface InlineEditRequest
```

A Ctrl/Cmd+I selection: its text and offsets, and the pixel offset just below its last line.

<a id="interface-LINE_HEIGHT_PX"></a>

**`LINE_HEIGHT_PX`** · `src/frontend/features/editor/ConsoleEditor.tsx:7` · constant · ×1 files · ×1 uses

```tsx
export const LINE_HEIGHT_PX
```

<a id="interface-PADDING_PX"></a>

**`PADDING_PX`** · `src/frontend/features/editor/ConsoleEditor.tsx:8` · constant · ×1 files · ×2 uses

```tsx
export const PADDING_PX
```
