# `src/frontend/features/workbench/MarkdownWorkbench.tsx`

The workbench for a Markdown file: Neovim, the editable rendered preview and the agent chat side by side.

Consumes:
- The shared workbench, which supplies the text Neovim and the disk last agreed on
- The project's display name for the file, if it has one

Provides:
- The preview follows saves and agent edits, except an edit that Neovim's session cannot take because it has stopped
- Edits made in the preview are written to the file, and Neovim merges them like any outside change

Invariants:
- Preview edits are written one at a time: overlapping writes could finish out of order and leave older text on disk

Facts:
- Diagram documents (Mermaid, markmap) fill the page height and are not editable in the preview
- A failed preview save shows in the workbench's notice and clears with the next preview save that works

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/features/editor/useEditorView.ts`](../editor/useEditorView.ts.md)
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
| [`MarkdownWorkbench`](#interface-MarkdownWorkbench) | function | ×0 | ×0 | One `.md` file in the workbench: Neovim, its rendered preview and the Pi chat drawer. | `src/frontend/features/workbench/MarkdownWorkbench.tsx:57-79` |

<a id="interface-MarkdownWorkbench"></a>

**`MarkdownWorkbench`** · `src/frontend/features/workbench/MarkdownWorkbench.tsx:57-79` · function · ×0 files · ×0 uses

```tsx
export function MarkdownWorkbench({ projectSlug, onNavigate, onModeLabel, ...props }: MarkdownWorkbenchProps)
```

One `.md` file in the workbench: Neovim, its rendered preview and the Pi chat drawer.

- The preview renders the synced text, so it follows every save and every agent edit
- An edit in the preview is written to the file; Neovim takes it like any change from outside, merged into unsaved edits
- Mermaid and markmap documents fill the page height
- `#file:` links in the preview go to `onNavigate`, the file's shown name to `onModeLabel`
