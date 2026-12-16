# `src/frontend/features/editor/RootFileView.tsx`

?

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](FilePanel.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](RawFileView.tsx.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](useWorkbenchEditor.ts.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](../notebook/NotebookDocument.tsx.md)
- [`src/frontend/features/notebook/notebookTextStore.ts`](../notebook/notebookTextStore.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/editor/FilePanel.tsx`](FilePanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RootFileView`](#interface-RootFileView) | function | ×0 | ×0 | Show `path` (absolute, inside a file root): image and PDF as such, text in Neovim (setting on) or read-only. | `src/frontend/features/editor/RootFileView.tsx:39-45` |
| [`RootFileViewProps`](#interface-RootFileViewProps) | interface | ×0 | ×0 |  | `src/frontend/features/editor/RootFileView.tsx:30-36` |

<a id="interface-RootFileView"></a>

**`RootFileView`** · `src/frontend/features/editor/RootFileView.tsx:39-45` · function · ×0 files · ×0 uses

```tsx
export function RootFileView(props: RootFileViewProps)
```

Show `path` (absolute, inside a file root): image and PDF as such, text in Neovim (setting on) or read-only.

<a id="interface-RootFileViewProps"></a>

**`RootFileViewProps`** · `src/frontend/features/editor/RootFileView.tsx:30-36` · interface · ×0 files · ×0 uses

```tsx
export interface RootFileViewProps
```
