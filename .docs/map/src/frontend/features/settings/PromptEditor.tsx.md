# `src/frontend/features/settings/PromptEditor.tsx`

Window for managing system prompts: edit, create, reorder and delete them, and insert reusable text blocks.

Opened from the settings menu. The backend keeps the prompts in its storage; a prompt can include shared snippets by writing `{{block}}`, which the backend resolves.

Consumes:
- The backend's prompt list, raw prompt texts, reusable blocks and saved order
- The app-wide undo for deletions, which delays the actual delete

Provides:
- After a save, create or delete, the resolved prompts every tab uses are refreshed

State:
- The open prompt's text and unsaved flag live only in this component

Facts:
- Opening another prompt discards unsaved edits without asking
- A new prompt is stored under a slug of its name; the backend refuses a slug that is taken, and the typed name stays with the reason below it
- Reordering previews while dragging and is saved once when the drag ends, also when it was cancelled; a failed order save is not reported
- A deleted prompt is only hidden until the undo period ends
- Inserting a block appends it at the end of the text, not at the cursor

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/LazySettings.ts`](LazySettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PromptEditor`](#interface-PromptEditor) | function | ×0 | ×0 | Floating window to edit, reorder, create and delete prompt files, with `{{block}}` insertion. | `src/frontend/features/settings/PromptEditor.tsx:41-258` |

<a id="interface-PromptEditor"></a>

**`PromptEditor`** · `src/frontend/features/settings/PromptEditor.tsx:41-258` · function · ×0 files · ×0 uses

```tsx
export function PromptEditor({ open, onClose }: PromptEditorProps)
```

Floating window to edit, reorder, create and delete prompt files, with `{{block}}` insertion.
