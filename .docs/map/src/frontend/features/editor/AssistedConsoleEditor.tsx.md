# `src/frontend/features/editor/AssistedConsoleEditor.tsx`

?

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
