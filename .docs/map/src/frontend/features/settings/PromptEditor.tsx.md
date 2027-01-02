# `src/frontend/features/settings/PromptEditor.tsx`

Window for managing system prompts: edit, create, reorder and delete them, and insert reusable text blocks.

Opened from the settings menu. The backend keeps the prompts in its storage; a prompt can include shared snippets by writing `{{block}}`, which the backend resolves.

Consumes:
- The backend's prompt list, raw prompt texts, reusable blocks and saved order
- The app-wide undo for deletions, which delays the actual delete

Provides:
- After a save or create, and after a delete is carried out, the resolved prompts every tab uses are refreshed
- Leaving a changed prompt by opening another one or closing the window saves it first
- A failed read, save, create or reorder shows its reason at the bottom of the window

Invariants:
- Opening a prompt or closing the window saves until nothing is unsaved and is dropped when a save is refused, so the typed text stays
- A prompt read that finds text typed meanwhile is discarded, so the open text is not replaced

State:
- The open prompt's text and the text the backend holds live only in this component; unsaved means the two differ

Facts:
- Code that resumes after an await reads the open text from a ref, as the rendered value is out of date
- The lists reload after a save without being awaited, so leaving a prompt does not wait for them
- Deleting a prompt drops its unsaved text; the delete itself only hides it until the undo period ends
- While a save of unsaved text runs the title reads `(saving)`, which tells why a close has not happened yet
- A new prompt is stored under a slug of its name; the backend refuses a slug that is taken, and the typed name stays
- Reordering previews while dragging and is saved once when the drag ends, also when it was cancelled; a refused order puts the list back to the stored one
- Reads, saves and reorders share one error text, which the next of them replaces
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
| [`PromptEditor`](#interface-PromptEditor) | function | ×0 | ×0 |  | `src/frontend/features/settings/PromptEditor.tsx:41-288` |

<a id="interface-PromptEditor"></a>

**`PromptEditor`** · `src/frontend/features/settings/PromptEditor.tsx:41-288` · function · ×0 files · ×0 uses

```tsx
export function PromptEditor({ onClose }: { onClose: () => void })
```
