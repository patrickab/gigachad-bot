# `src/frontend/features/editor/EditorViewSwitch.tsx`

?

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/ui/ViewSwitch.tsx`](../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/features/editor/useEditorView.ts`](useEditorView.ts.md)

## Imported by

- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShowAsToggle`](#interface-ShowAsToggle) | function | ×1 | ×1 | C4 "Show as" switch for tool artifacts: rendered view first, source text second. | `src/frontend/features/editor/EditorViewSwitch.tsx:18-29` |
| [`ViewPills`](#interface-ViewPills) | function | ×1 | ×1 |  | `src/frontend/features/editor/EditorViewSwitch.tsx:4-15` |

<a id="interface-ShowAsToggle"></a>

**`ShowAsToggle`** · `src/frontend/features/editor/EditorViewSwitch.tsx:18-29` · function · ×1 files · ×1 uses

```tsx
export function ShowAsToggle({ view, onViewChange }: { view: EditorView; onViewChange: (v: EditorView) => void })
```

C4 "Show as" switch for tool artifacts: rendered view first, source text second.

<a id="interface-ViewPills"></a>

**`ViewPills`** · `src/frontend/features/editor/EditorViewSwitch.tsx:4-15` · function · ×1 files · ×1 uses

```tsx
export function ViewPills({ view, onViewChange }: { view: EditorView; onViewChange: (v: EditorView) => void })
```
