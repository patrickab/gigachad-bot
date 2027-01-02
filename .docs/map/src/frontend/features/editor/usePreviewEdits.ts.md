# `src/frontend/features/editor/usePreviewEdits.ts`

Stores edits made in a rendered Markdown preview straight to the file, and says what the preview shows meanwhile.

While Neovim runs it holds the text, so an edit made in the preview cannot go through the editor: it is written to the file and, beside unsaved edits, handed to Neovim too. The text document editor uses it that way, and the Markdown document hook uses it without Neovim.

Consumes:
- The file's last read text and Neovim's unsaved text
- Callbacks to write the file, edit Neovim's buffer, read the file again, report a failure and take over a refused edit
- The shared rules that tell a write refused over the stored text from one whose file is gone

Provides:
- The preview shows the latest edit until the file has it; an edit that could not be saved is reported and disappears
- An edit of a file that is gone is handed to Neovim when it takes it, and is still reported
- Writes run one at a time, so an older text cannot land last
- A way to wait for the edits made so far, which says whether the last one was saved or taken over

Invariants:
- The callbacks passed in must be stable: the edit handler changes with them, and the memoized preview then renders again

State:
- The preview's own latest text until the file moves past it, and the last failed edit with its base

Facts:
- An edit made on top of a failed one is written over the failed one's base, so it carries both
- The file is read again after the latest write, whether it succeeded or not
- A refused edit of unsaved lines still goes to Neovim, because the file cannot take it

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/useMarkdownDocument.ts`](useMarkdownDocument.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePreviewEdits`](#interface-usePreviewEdits) | function | ×2 | ×2 | The text a preview shows and its `edit` handler, which changes with the callbacks passed in. | `src/frontend/features/editor/usePreviewEdits.ts:45-112` |

<a id="interface-usePreviewEdits"></a>

**`usePreviewEdits`** · `src/frontend/features/editor/usePreviewEdits.ts:45-112` · function · ×2 files · ×2 uses

```ts
export function usePreviewEdits({ text: storedText, unsaved = null, editUnsaved = hasNoNeovim, write, refresh, report, onRefused }: PreviewEditsOptions)
```

The text a preview shows and its `edit` handler, which changes with the callbacks passed in.

- An edit is stored at once, merged with changes made elsewhere meanwhile. Made in or beside Neovim's unsaved edits it goes to Neovim too, and those stay unsaved. So does an edit of a file that is gone
- The preview shows the latest edit until the file has it. An edit that could not be saved is reported and disappears
- `settled` waits for the edits made so far, false when the last one was not saved
