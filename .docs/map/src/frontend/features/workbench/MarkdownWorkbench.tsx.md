# `src/frontend/features/workbench/MarkdownWorkbench.tsx`

The workbench for a Markdown file: Neovim, the editable rendered preview and the agent chat side by side.

Consumes:
- The shared workbench, which supplies the text Neovim and the disk last agreed on and reads the file again on request
- The shared handling of preview edits, which orders the writes and names the text each edit was made from
- The project's display name for the file, if it has one

Provides:
- The preview follows saves and agent edits, except one that Neovim's session cannot take because it is not open
- Edits made in the preview are written to the file merged with changes made there meanwhile, and Neovim merges them like any outside change

Invariants:
- The callbacks given to the preview edits keep their identity between renders, or the whole Markdown is parsed again
- The preview page is keyed by path: one kept across a buffer switch would show the previous file's unanswered edit and send it as the base of an edit to the new file

Facts:
- Diagram documents (Mermaid, markmap) fill the page height and are not editable in the preview
- A failed or refused preview edit shows in the workbench's notice and clears with the next preview edit that is saved

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/markdown/selectionToMarkdown.ts`](../../components/content/markdown/selectionToMarkdown.ts.md)
- [`src/frontend/components/content/passages/CommentTray.tsx`](../../components/content/passages/CommentTray.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/content/passages/commentStore.ts`](../../components/content/passages/commentStore.ts.md)
- [`src/frontend/components/content/passages/passage.ts`](../../components/content/passages/passage.ts.md)
- [`src/frontend/components/content/passages/sourceLines.ts`](../../components/content/passages/sourceLines.ts.md)
- [`src/frontend/components/content/passages/useSendComments.ts`](../../components/content/passages/useSendComments.ts.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/features/editor/useEditorView.ts`](../editor/useEditorView.ts.md)
- [`src/frontend/features/editor/usePreviewEdits.ts`](../editor/usePreviewEdits.ts.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](InsertIntoDocument.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)
- [`src/frontend/features/workbench/pages.ts`](pages.ts.md)
- [`src/frontend/features/workbench/useWorkbenchNotice.ts`](useWorkbenchNotice.ts.md)
- [`src/frontend/hooks/useModeLabel.ts`](../../hooks/useModeLabel.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/workbench/LazyWorkbench.ts`](LazyWorkbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarkdownWorkbench`](#interface-MarkdownWorkbench) | function | ×0 | ×0 | One `.md` file in the workbench: Neovim, its rendered preview and the Pi chat drawer. | `src/frontend/features/workbench/MarkdownWorkbench.tsx:120-133` |

<a id="interface-MarkdownWorkbench"></a>

**`MarkdownWorkbench`** · `src/frontend/features/workbench/MarkdownWorkbench.tsx:120-133` · function · ×0 files · ×0 uses

```tsx
export function MarkdownWorkbench({ projectSlug, onNavigate, onModeLabel, ...props }: MarkdownWorkbenchProps)
```

One `.md` file in the workbench: Neovim, its rendered preview and the Pi chat drawer.

- The preview renders what Neovim holds: unsaved typing shows at once, and every save and agent edit
- An edit in the preview is written to the file, merged with changes made there meanwhile; Neovim takes it like any change from outside, merged into unsaved edits
- An edit refused because the same lines changed is told in the notice
- Mermaid and markmap documents fill the page height
- `#file:` links in the preview go to `onNavigate`, the file's shown name to `onModeLabel`
