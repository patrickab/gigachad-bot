# `src/frontend/features/settings/PromptEditor.tsx`

?

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../../lib/backend/resources.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/LazySettings.ts`](LazySettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PromptEditor`](#interface-PromptEditor) | function | ×0 | ×0 | Floating window to edit, reorder, create and delete prompt files, with `{{block}}` insertion. | `src/frontend/features/settings/PromptEditor.tsx:35-263` |

<a id="interface-PromptEditor"></a>

**`PromptEditor`** · `src/frontend/features/settings/PromptEditor.tsx:35-263` · function · ×0 files · ×0 uses

```tsx
export function PromptEditor({ open, onClose }: PromptEditorProps)
```

Floating window to edit, reorder, create and delete prompt files, with `{{block}}` insertion.
