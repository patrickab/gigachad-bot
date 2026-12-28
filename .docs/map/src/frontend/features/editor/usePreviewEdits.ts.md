# `src/frontend/features/editor/usePreviewEdits.ts`

Stores edits made in the rendered Markdown preview beside Neovim, and says what the preview shows meanwhile.

While Neovim runs it holds the text, so an edit made in the preview cannot go through the editor: it is written to the file and, beside unsaved edits, handed to Neovim too. The text document editor and the Markdown workbench use it.

Consumes:
- The file's last read text and Neovim's unsaved text
- Callbacks to write the file, edit Neovim's buffer, read the file again and report a failure

Provides:
- The preview shows the latest edit until the file has it; an edit that could not be saved is reported and disappears
- Writes run one at a time, so an older text cannot land last
- A way to wait for the edits made so far

Invariants:
- The callbacks passed in must be stable: the edit handler changes with them, and the memoized preview then renders again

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
