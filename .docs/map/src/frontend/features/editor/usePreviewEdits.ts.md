# `src/frontend/features/editor/usePreviewEdits.ts`

Edits made in a rendered Markdown preview, written straight to the file: for the workbench and for the document editor…

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePreviewEdits`](#interface-usePreviewEdits) | function | ×2 | ×2 | The text a preview shows and its `edit` handler. Pass stable callbacks: `edit` changes with them, and the preview… | `src/frontend/features/editor/usePreviewEdits.ts:46-105` |

<a id="interface-usePreviewEdits"></a>

**`usePreviewEdits`** · `src/frontend/features/editor/usePreviewEdits.ts:46-105` · function · ×2 files · ×2 uses

```ts
export function usePreviewEdits({ text: storedText, unsaved, editUnsaved, write, refresh, report }: PreviewEditsOptions)
```

The text a preview shows and its `edit` handler. Pass stable callbacks: `edit` changes with them, and the preview renders again.

- Writes run one at a time, overlapping ones could leave the older text on disk
- An edit made on top of one that failed carries both, so it is written over the text the failed one was made from
- After the last write the preview shows the file's text again. While `text` did not follow, it keeps showing what was stored
- When the last write failed, the preview goes back to the file's text at once
- `settled` waits for the edits made so far, false when the last one was not saved
