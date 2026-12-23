# `src/frontend/features/workbench/MarkdownWorkbench.tsx`

?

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
