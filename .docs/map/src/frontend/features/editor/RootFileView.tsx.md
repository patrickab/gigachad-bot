# `src/frontend/features/editor/RootFileView.tsx`

?

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/HtmlFrame.tsx`](../../components/content/HtmlFrame.tsx.md)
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
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/editor/FilePanel.tsx`](FilePanel.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FilePreview`](#interface-FilePreview) | function | ×1 | ×1 | `path` to look at, never to edit: image and PDF as such, HTML as an isolated page, other text rendered; follows the… | `src/frontend/features/editor/RootFileView.tsx:54-57` |
| [`RootFileView`](#interface-RootFileView) | function | ×0 | ×0 | Show `path` (absolute, inside a file root): image and PDF as such, text in Neovim (setting on) or read-only. | `src/frontend/features/editor/RootFileView.tsx:41-47` |
| [`RootFileViewProps`](#interface-RootFileViewProps) | interface | ×0 | ×0 |  | `src/frontend/features/editor/RootFileView.tsx:32-38` |

<a id="interface-FilePreview"></a>

**`FilePreview`** · `src/frontend/features/editor/RootFileView.tsx:54-57` · function · ×1 files · ×1 uses

```tsx
export function FilePreview({ path, title }: { path: string; title: string })
```

`path` to look at, never to edit: image and PDF as such, HTML as an isolated page, other text rendered; follows the file.

<a id="interface-RootFileView"></a>

**`RootFileView`** · `src/frontend/features/editor/RootFileView.tsx:41-47` · function · ×0 files · ×0 uses

```tsx
export function RootFileView(props: RootFileViewProps)
```

Show `path` (absolute, inside a file root): image and PDF as such, text in Neovim (setting on) or read-only.

<a id="interface-RootFileViewProps"></a>

**`RootFileViewProps`** · `src/frontend/features/editor/RootFileView.tsx:32-38` · interface · ×0 files · ×0 uses

```tsx
export interface RootFileViewProps
```
