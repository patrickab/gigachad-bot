# `src/frontend/features/workbench`

The desktop workspace for editing a Markdown file, LaTeX project or notebook together with an agent chat.

Markdown files, LaTeX projects and Jupyter notebooks are edited here while an agent works on the same file; PDFs and saved canvases, which open in views of other features, get the same chat without an editor if the user has host access. Agents need a real file, so the backend first moves a Markdown or LaTeX document stored in the app to disk and the tab takes over its new path (`usePreparedWorkbench.ts`); a stored PDF is read from its copy on disk, and a stored canvas stays in the app.

The layouts differ by kind. A Markdown file has its chat as the tab's main view and the file in the right panel, edited there in its rendered page or as text without Neovim, where passages can be commented and sent to the chat; that document can also float as a window (`MarkdownWorkbench.tsx`). A LaTeX project or notebook shows in the center either the rendered document or Neovim, with the chat in the right panel (`DocumentFrame.tsx`). For LaTeX the Neovim session follows the files and the backend merges outside changes, from an agent or the preview, into unsaved edits, while the rendered half shows the built PDF. A notebook stays the source of truth, and Neovim edits a text form of it that never exists on disk.

Each file, or LaTeX project folder, keeps its own linked agent threads. A workbench opened from an agent thread shows that thread until a first message sent from here attaches it to the document (`WorkbenchChat.tsx`). The chat beside a viewed file starts once it is opened (`FileChat.tsx`).

## Boundaries

- Start-page code reaches the Markdown and notebook workbenches and the file chat only through the on-demand loader: a static import puts them into the start page's bundle
- The LaTeX feature builds its editing view on the shared workbench here and draws the rendered pane itself
- The app shell keys a LaTeX or Markdown workbench by its item's session key, so that a renamed file or another buffer of the LaTeX project keeps the editor mounted (`src/frontend/app/_components/WorkspaceSurface.tsx`)

## Where to change

- Add an editing view for another kind of file: `src/frontend/features/workbench/LazyWorkbench.ts`, `src/frontend/features/workbench/MarkdownWorkbench.tsx`, `src/frontend/features/workbench/Workbench.tsx`
- Change the layout of a LaTeX or notebook workbench, its view switch or page resizing: `src/frontend/features/workbench/DocumentFrame.tsx`, `src/frontend/features/workbench/WorkbenchSplit.tsx`
- Change how a file's agent threads are listed, switched, archived or started: `src/frontend/features/workbench/DocumentChat.tsx`, `src/frontend/features/workbench/WorkbenchChat.tsx`
- Change how a stored document is moved to disk before editing: `src/frontend/features/workbench/usePreparedWorkbench.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`DocumentChat.tsx`](workbench/DocumentChat.tsx.md)               | The chat panel beside an open file: the file's agent thread, its model controls and the menu of its earlier threads. |
| [`DocumentFrame.tsx`](workbench/DocumentFrame.tsx.md)             | Lays out a LaTeX document or notebook: its page or its editor in the center, its chat beside it in the right panel. |
| [`FileChat.tsx`](workbench/FileChat.tsx.md)                       | The agent chat beside a file that is only viewed, such as a PDF or a canvas. |
| [`InsertIntoDocument.tsx`](workbench/InsertIntoDocument.tsx.md)   | Inserts a saved plot or diagram into the workbench document being edited in Neovim. |
| [`LazyWorkbench.ts`](workbench/LazyWorkbench.ts.md)               | Loads the Markdown and notebook workbenches and the file chat on demand, outside the start page's bundle. |
| [`MarkdownWorkbench.tsx`](workbench/MarkdownWorkbench.tsx.md)     | The workbench for a Markdown file: Neovim, the editable rendered preview and the agent chat side by side. |
| [`NotebookWorkbench.tsx`](workbench/NotebookWorkbench.tsx.md)     | The workbench for a Jupyter notebook: the notebook view, optional Neovim editing of its cells, and the agent chat. |
| [`Workbench.tsx`](workbench/Workbench.tsx.md)                     | The desktop workspace for editing a LaTeX file or project: Neovim, the rendered result and an agent chat. |
| [`WorkbenchChat.tsx`](workbench/WorkbenchChat.tsx.md)             | A workbench's chat: the file's thread, quotes and messages sent into it, and the chat as the tab's main view. |
| [`WorkbenchNotes.tsx`](workbench/WorkbenchNotes.tsx.md)           | The short texts of a workbench: a note in place of content, and what went wrong. |
| [`WorkbenchSplit.tsx`](workbench/WorkbenchSplit.tsx.md)           | Decides how a workbench splits editor and rendered file: the view switch, page sizes and drag-to-resize edges. |
| [`quote.ts`](workbench/quote.ts.md)                               | Turns lines selected in Neovim into a quote for the chat draft, with file name and line range. |
| [`snapWorkbenchView.tsx`](workbench/snapWorkbenchView.tsx.md)     | Lets the workbench's document float or snap aside while its chat fills the tab. |
| [`usePreparedWorkbench.ts`](workbench/usePreparedWorkbench.ts.md) | Gets a file ready on disk before the workbench opens it, asking the backend only once per file. |
| [`useWorkbenchNotice.ts`](workbench/useWorkbenchNotice.ts.md)     | Holds the single error notice a workbench shows when something beside the editor fails. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
- [`src/frontend/components/content/passages/`](../components/content/passages.md)
- [`src/frontend/components/content/pdf/`](../components/content/pdf.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/components/ui/top-bar/`](../components/ui/top-bar.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/features/notebook/`](notebook.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/threads/`](threads.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/latex/`](latex.md)
- [`src/frontend/features/mobile/workbench/`](mobile/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReportNotice`](workbench/useWorkbenchNotice.ts.md#interface-ReportNotice) | type | ×3 | ×5 | Report what went wrong in `source`, null once its next attempt worked. | `src/frontend/features/workbench/useWorkbenchNotice.ts:7` |
| [`usePreparedWorkbench`](workbench/usePreparedWorkbench.ts.md#interface-usePreparedWorkbench) | function | ×2 | ×2 | A stored document moves to disk, its new path goes to `onMoved`. Other paths of the same `sessionKey`, a rename or a… | `src/frontend/features/workbench/usePreparedWorkbench.ts:27-64` |
| [`InsertIntoDocument`](workbench/InsertIntoDocument.tsx.md#interface-InsertIntoDocument) | function | ×1 | ×1 |  | `src/frontend/features/workbench/InsertIntoDocument.tsx:15-47` |
| [`LazyFileChat`](workbench/LazyWorkbench.ts.md#interface-LazyFileChat) | constant | ×1 | ×2 |  | `src/frontend/features/workbench/LazyWorkbench.ts:16-19` |
| [`LazyMarkdownWorkbench`](workbench/LazyWorkbench.ts.md#interface-LazyMarkdownWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:6-9` |
| [`LazyNotebookWorkbench`](workbench/LazyWorkbench.ts.md#interface-LazyNotebookWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:11-14` |
| [`Workbench`](workbench/Workbench.tsx.md#interface-Workbench) | function | ×1 | ×1 | One file, or the files of one LaTeX project: the rendered pane or Neovim in the center, the chat on the right. It opens… | `src/frontend/features/workbench/Workbench.tsx:90-164` |
| [`WorkbenchComments`](workbench/Workbench.tsx.md#interface-WorkbenchComments) | interface | ×1 | ×1 | The chat that takes the comments on the workbench's files. | `src/frontend/features/workbench/Workbench.tsx:50-55` |
| [`WorkbenchProps`](workbench/Workbench.tsx.md#interface-WorkbenchProps) | interface | ×1 | ×1 |  | `src/frontend/features/workbench/Workbench.tsx:64-84` |
| [`useWorkbenchNotice`](workbench/useWorkbenchNotice.ts.md#interface-useWorkbenchNotice) | function | ×1 | ×1 | The latest notice wins. Reporting null clears it only when it came from the same source. | `src/frontend/features/workbench/useWorkbenchNotice.ts:15-21` |
| [`workbenchView`](workbench/snapWorkbenchView.tsx.md#interface-workbenchView) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/snapWorkbenchView.tsx:12-20` |

**`ReportNotice`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:7` · type · ×3 files · ×5 uses

```ts
export type ReportNotice
```

Report what went wrong in `source`, null once its next attempt worked.

**`usePreparedWorkbench`** · `src/frontend/features/workbench/usePreparedWorkbench.ts:27-64` · function · ×2 files · ×2 uses

```ts
export function usePreparedWorkbench(path: string, onMoved: (path: string) => void, sessionKey?: string)
```

A stored document moves to disk, its new path goes to `onMoved`.
Other paths of the same `sessionKey`, a rename or a LaTeX buffer switch, stay ready.

**`InsertIntoDocument`** · `src/frontend/features/workbench/InsertIntoDocument.tsx:15-47` · function · ×1 files · ×1 uses

```tsx
export function InsertIntoDocument({ path, projectSlug, editor, onNotice }: {
  path: string
  /** The project whose saved visuals are offered beside the global ones, null for a file outside any. */
  projectSlug: string | null
  editor: WorkbenchEditorActions
  onNotice: ReportNotice
})
```

**`LazyFileChat`** · `src/frontend/features/workbench/LazyWorkbench.ts:16-19` · constant · ×1 files · ×2 uses

```ts
export const LazyFileChat
```

**`LazyMarkdownWorkbench`** · `src/frontend/features/workbench/LazyWorkbench.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyMarkdownWorkbench
```

**`LazyNotebookWorkbench`** · `src/frontend/features/workbench/LazyWorkbench.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyNotebookWorkbench
```

**`Workbench`** · `src/frontend/features/workbench/Workbench.tsx:90-164` · function · ×1 files · ×1 uses

```tsx
export function Workbench({ path, project, onPathChange, renderPane, status, tools, notices, onSaved, quoteLanguage, onForwardSearch, originThread, ...chatProps }: WorkbenchProps)
```

One file, or the files of one LaTeX project: the rendered pane or Neovim in the center, the chat on the right. It opens on the rendered pane with the chat.
The chat is linked to the project folder, else to the file.

**`WorkbenchComments`** · `src/frontend/features/workbench/Workbench.tsx:50-55` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchComments extends Pick<WorkbenchChatState, "submit">
```

The chat that takes the comments on the workbench's files.

**`WorkbenchProps`** · `src/frontend/features/workbench/Workbench.tsx:64-84` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchProps extends WorkbenchChatProps
```

**`useWorkbenchNotice`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:15-21` · function · ×1 files · ×1 uses

```ts
export function useWorkbenchNotice(): WorkbenchNoticeChannel
```

The latest notice wins. Reporting null clears it only when it came from the same source.

**`workbenchView`** · `src/frontend/features/workbench/snapWorkbenchView.tsx:12-20` · constant · ×1 files · ×1 uses

```tsx
export const workbenchView
```
