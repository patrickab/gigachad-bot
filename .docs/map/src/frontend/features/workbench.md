# `src/frontend/features/workbench`

The desktop workspace for editing a file: Neovim, the rendered result and an agent chat side by side.

Markdown files, Jupyter notebooks and LaTeX projects are edited here together with an agent; PDFs and saved canvases, which open in views of other features, get the same chat without Neovim if the user has host access. Neovim and agents need a real file, so the backend first moves a Markdown or LaTeX document stored in the app to disk and the tab takes over its new path; a stored PDF is read from its copy on disk, and a stored canvas stays in the app. The Neovim session then follows the file: the rendered pane of a Markdown file shows the text Neovim and the disk last agreed on, that of a LaTeX project its built PDF, and the backend merges outside changes, from an agent or the preview, into unsaved edits. A notebook works the other way round: it stays the source of truth, and Neovim edits a text form of it that never exists on disk. The chat starts a thread only once its drawer is open, and each file or project keeps its own linked threads.

## Boundaries

- Start-page code reaches the Markdown and notebook workbenches and the file chat only through the on-demand loader: a static import puts them into the start page's bundle
- The LaTeX feature builds its editing view on the shared workbench here and draws the rendered pane itself
- The shared workbench must not be remounted for another file of the same LaTeX project or for a renamed file: the running Neovim session takes the later path. Another Markdown file gets a new workbench and session

## Where to change

- Add an editing view for another kind of file: `src/frontend/features/workbench/LazyWorkbench.ts`, `src/frontend/features/workbench/MarkdownWorkbench.tsx`, `src/frontend/features/workbench/Workbench.tsx`
- Change the pane layout, the view switch or resizing: `src/frontend/features/workbench/WorkbenchFrame.tsx`, `src/frontend/features/workbench/WorkbenchSplit.tsx`
- Change how a file's agent threads are listed, switched, archived or started: `src/frontend/features/workbench/DocumentChat.tsx`
- Change how a stored document is moved to disk before editing: `src/frontend/features/workbench/usePreparedWorkbench.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`DocumentChat.tsx`](workbench/DocumentChat.tsx.md)               | The chat panel beside an open file: the file's agent thread, its model controls and the menu of its earlier threads. |
| [`FileChat.tsx`](workbench/FileChat.tsx.md)                       | The agent chat beside a file that is only viewed, such as a PDF or a canvas. |
| [`InsertIntoDocument.tsx`](workbench/InsertIntoDocument.tsx.md)   | The workbench's "Insert" control: a saved plot or diagram goes below Neovim's cursor, or into the image placeholder of… |
| [`LazyWorkbench.ts`](workbench/LazyWorkbench.ts.md)               | Loads the Markdown and notebook workbenches and the file chat on demand, outside the start page's bundle. |
| [`MarkdownWorkbench.tsx`](workbench/MarkdownWorkbench.tsx.md)     | The workbench for a Markdown file: Neovim, the editable rendered preview and the agent chat side by side. |
| [`NotebookWorkbench.tsx`](workbench/NotebookWorkbench.tsx.md)     | The workbench for a Jupyter notebook: the notebook view, optional Neovim editing of its cells, and the agent chat. |
| [`Workbench.tsx`](workbench/Workbench.tsx.md)                     | The desktop workspace for editing a file or LaTeX project: Neovim, the rendered result and an agent chat. |
| [`WorkbenchChat.tsx`](workbench/WorkbenchChat.tsx.md)             | The chat drawer of a workbench, including putting quoted lines from the editor into the message draft. |
| [`WorkbenchFrame.tsx`](workbench/WorkbenchFrame.tsx.md)           | The layout of a workbench: editor page and rendered pane side by side, the chat drawer and the top bar controls. |
| [`WorkbenchSplit.tsx`](workbench/WorkbenchSplit.tsx.md)           | Decides how a workbench splits editor and rendered file: the view switch, page sizes and drag-to-resize edges. |
| [`pages.ts`](workbench/pages.ts.md)                               | The shared styles of the workbench's pages: Neovim, the Markdown preview and the notebook. |
| [`quote.ts`](workbench/quote.ts.md)                               | Turns lines selected in Neovim into a quote for the chat draft, with file name and line range. |
| [`snapWorkbenchView.tsx`](workbench/snapWorkbenchView.tsx.md)     | The workbench's document as a view that floats and snaps (`components/ui/snap-view`), while its chat fills the tab. |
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
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/latex/`](latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReportNotice`](workbench/useWorkbenchNotice.ts.md#interface-ReportNotice) | type | ×2 | ×4 | Report what went wrong in `source`, null once its next attempt worked. | `src/frontend/features/workbench/useWorkbenchNotice.ts:6` |
| [`workbenchView`](workbench/snapWorkbenchView.tsx.md#interface-workbenchView) | constant | ×2 | ×2 |  | `src/frontend/features/workbench/snapWorkbenchView.tsx:14-23` |
| [`InsertIntoDocument`](workbench/InsertIntoDocument.tsx.md#interface-InsertIntoDocument) | function | ×1 | ×1 |  | `src/frontend/features/workbench/InsertIntoDocument.tsx:18-49` |
| [`LazyFileChat`](workbench/LazyWorkbench.ts.md#interface-LazyFileChat) | constant | ×1 | ×2 |  | `src/frontend/features/workbench/LazyWorkbench.ts:16-19` |
| [`LazyMarkdownWorkbench`](workbench/LazyWorkbench.ts.md#interface-LazyMarkdownWorkbench) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the workbench kinds and the file chat in the start… | `src/frontend/features/workbench/LazyWorkbench.ts:6-9` |
| [`LazyNotebookWorkbench`](workbench/LazyWorkbench.ts.md#interface-LazyNotebookWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:11-14` |
| [`Workbench`](workbench/Workbench.tsx.md#interface-Workbench) | function | ×1 | ×1 | One file, or the files of one LaTeX project, as an Overleaf-like workspace: Neovim on the left, the rendered file in… | `src/frontend/features/workbench/Workbench.tsx:115-190` |
| [`WorkbenchComments`](workbench/Workbench.tsx.md#interface-WorkbenchComments) | interface | ×1 | ×1 | Where the comments on the workbench's files go: its chat. | `src/frontend/features/workbench/Workbench.tsx:61-66` |
| [`WorkbenchPane`](workbench/Workbench.tsx.md#interface-WorkbenchPane) | interface | ×1 | ×1 | What the rendered pane draws from: where it sits, the synced text, why it could not load, and what it may do to Neovim. | `src/frontend/features/workbench/Workbench.tsx:41-58` |
| [`WorkbenchProps`](workbench/Workbench.tsx.md#interface-WorkbenchProps) | interface | ×1 | ×1 |  | `src/frontend/features/workbench/Workbench.tsx:76-100` |
| [`usePreparedWorkbench`](workbench/usePreparedWorkbench.ts.md#interface-usePreparedWorkbench) | function | ×1 | ×1 | Get the workbench item at `path` ready before it mounts: a stored document moves to disk, its new path goes to… | `src/frontend/features/workbench/usePreparedWorkbench.ts:39-76` |
| [`useWorkbenchNotice`](workbench/useWorkbenchNotice.ts.md#interface-useWorkbenchNotice) | function | ×1 | ×1 | The notice channel of one workbench, shown in its top bar's status. | `src/frontend/features/workbench/useWorkbenchNotice.ts:21-27` |

**`ReportNotice`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:6` · type · ×2 files · ×4 uses

```ts
export type ReportNotice
```

Report what went wrong in `source`, null once its next attempt worked.

**`workbenchView`** · `src/frontend/features/workbench/snapWorkbenchView.tsx:14-23` · constant · ×2 files · ×2 uses

```tsx
export const workbenchView
```

**`InsertIntoDocument`** · `src/frontend/features/workbench/InsertIntoDocument.tsx:18-49` · function · ×1 files · ×1 uses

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

Own module, like LazyAnnotatedPdfViewer: a static import would put the workbench kinds and the file chat in the start page's bundle.

**`LazyNotebookWorkbench`** · `src/frontend/features/workbench/LazyWorkbench.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyNotebookWorkbench
```

**`Workbench`** · `src/frontend/features/workbench/Workbench.tsx:115-190` · function · ×1 files · ×1 uses

```tsx
export function Workbench({ path, project, onPathChange, onClose, renderPane, status, center, notices, onSaved, quoteLanguage, onForwardSearch, originThread, isPaneDrawnLater = false, ...chatProps }: WorkbenchProps)
```

One file, or the files of one LaTeX project, as an Overleaf-like workspace: Neovim on the left, the rendered file in the middle, the Pi chat in a drawer on the right.

- Every open file follows its file on disk, whoever writes it (the chat, another agent, a terminal, another device): a change is read and handed to Neovim, the backend merges it into unsaved edits
- Visual-mode `<leader>a` in Neovim quotes the selected lines into the chat draft, opening the drawer if it is closed
- Normal-mode `<leader>v` in a `.tex` buffer goes to `onForwardSearch` with its file and cursor line
- The chat's session is linked to the project folder, else to the file. The backend picks its folder, its first message names the project (`Project: <folder>, root: <root>`) or the file (`File: <path>`)
- A pasted image is stored in `imgs/` next to the shown file and pasted as its reference, Ctrl+Shift+V fills an `example-image` placeholder on the cursor line with it
- The top bar's status renders into its `workbenchStatus` slot, `center` into its `center` slot while Neovim is enabled
- Its document can leave the tab for a window or panel (`snapWorkbenchView`), the chat then fills the tab
- Until the item shows a chat of its own, its chat is the one the document was opened from (`originThread`), attached once the drawer opens or the document leaves the tab
- One notice in the status says why the latest thing beside the editor did not work, the owner's and the editor's alike

**`WorkbenchComments`** · `src/frontend/features/workbench/Workbench.tsx:61-66` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchComments extends Pick<WorkbenchChatState, "submit">
```

Where the comments on the workbench's files go: its chat.

**`WorkbenchPane`** · `src/frontend/features/workbench/Workbench.tsx:41-58` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchPane
```

What the rendered pane draws from: where it sits, the synced text, why it could not load, and what it may do to Neovim.

**`WorkbenchProps`** · `src/frontend/features/workbench/Workbench.tsx:76-100` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchProps extends WorkbenchChatProps
```

**`usePreparedWorkbench`** · `src/frontend/features/workbench/usePreparedWorkbench.ts:39-76` · function · ×1 files · ×1 uses

```ts
export function usePreparedWorkbench(path: string, onMoved: (path: string) => void, sessionKey?: string)
```

Get the workbench item at `path` ready before it mounts: a stored document moves to disk, its new path goes to `onMoved`.

- `ready` is false until the backend answers
- The path `onMoved` hands back counts as prepared, so the item's new path does not prepare again
- A renamed file stays prepared: its item keeps the path it was opened under as `sessionKey`, and `path` is its current path
- Another file of the same session (`sessionKey`, a LaTeX project's buffer switch) stays prepared too, whatever path the session was prepared under
- `error` says why preparing `path` failed, `retry` asks again. Another path clears it

**`useWorkbenchNotice`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:21-27` · function · ×1 files · ×1 uses

```ts
export function useWorkbenchNotice(): WorkbenchNoticeChannel
```

The notice channel of one workbench, shown in its top bar's status.

- The latest reported notice wins, whatever its source
- A success of the source the shown notice came from clears it, a success of another source leaves it
