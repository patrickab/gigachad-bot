# `src/frontend/features/editor/ConsoleEditor.tsx`

?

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
| [`ConsoleEditor`](#interface-ConsoleEditor) | function | ×1 | ×3 | Code editor made of a transparent textarea over a Shiki-highlighted backdrop, with a line-number gutter. | `src/frontend/features/editor/ConsoleEditor.tsx:32-114` |
| [`InlineEditRequest`](#interface-InlineEditRequest) | interface | ×1 | ×1 | A Ctrl/Cmd+I selection: its text and offsets, and the pixel offset just below its last line. | `src/frontend/features/editor/ConsoleEditor.tsx:13-18` |
| [`LINE_HEIGHT_PX`](#interface-LINE_HEIGHT_PX) | constant | ×1 | ×1 |  | `src/frontend/features/editor/ConsoleEditor.tsx:7` |
| [`PADDING_PX`](#interface-PADDING_PX) | constant | ×1 | ×2 |  | `src/frontend/features/editor/ConsoleEditor.tsx:8` |

<a id="interface-ConsoleEditor"></a>

**`ConsoleEditor`** · `src/frontend/features/editor/ConsoleEditor.tsx:32-114` · function · ×1 files · ×3 uses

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
