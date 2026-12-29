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

| Name                                                                  | Description |
| --------------------------------------------------------------------- | --- |
| [`DocumentChat.tsx`](workbench/DocumentChat.tsx.md)                   | The chat panel beside an open file: the file's agent thread, its model controls and the menu of its earlier threads. |
| [`FileChat.tsx`](workbench/FileChat.tsx.md)                           | The agent chat beside a file that is only viewed, such as a PDF or a canvas. |
| [`InsertIntoDocument.tsx`](workbench/InsertIntoDocument.tsx.md)       | Inserts a saved plot or diagram into the workbench document being edited in Neovim. |
| [`JoinedHalves.tsx`](workbench/JoinedHalves.tsx.md)                   | Document and editor as one surface: the seam between them moves, and its grip pulls them apart like a rubber band. |
| [`LazyWorkbench.ts`](workbench/LazyWorkbench.ts.md)                   | Loads the Markdown and notebook workbenches and the file chat on demand, outside the start page's bundle. |
| [`MarkdownWorkbench.tsx`](workbench/MarkdownWorkbench.tsx.md)         | The workbench for a Markdown file: Neovim, the editable rendered preview and the agent chat side by side. |
| [`NotebookWorkbench.tsx`](workbench/NotebookWorkbench.tsx.md)         | The workbench for a Jupyter notebook: the notebook view, optional Neovim editing of its cells, and the agent chat. |
| [`Workbench.tsx`](workbench/Workbench.tsx.md)                         | The desktop workspace for editing a file or LaTeX project: Neovim, the rendered result and an agent chat. |
| [`WorkbenchChat.tsx`](workbench/WorkbenchChat.tsx.md)                 | The chat drawer of a workbench, including putting quoted lines from the editor into the message draft. |
| [`WorkbenchFrame.tsx`](workbench/WorkbenchFrame.tsx.md)               | The layout of a workbench: editor page and rendered pane side by side, the chat drawer and the top bar controls. |
| [`WorkbenchSplit.tsx`](workbench/WorkbenchSplit.tsx.md)               | Decides how a workbench splits editor and rendered file: the view switch, page sizes and drag-to-resize edges. |
| [`arrangement.ts`](workbench/arrangement.ts.md)                       | Where a workbench's parts lie: chat and rendered pane share the center and the left sidebar, the editor opens in the… |
| [`quote.ts`](workbench/quote.ts.md)                                   | Turns lines selected in Neovim into a quote for the chat draft, with file name and line range. |
| [`snapWorkbenchView.tsx`](workbench/snapWorkbenchView.tsx.md)         | Lets the workbench's document float or snap aside while its chat fills the tab. |
| [`usePreparedWorkbench.ts`](workbench/usePreparedWorkbench.ts.md)     | Gets a file ready on disk before the workbench opens it, asking the backend only once per file. |
| [`useScaledWhileResizing.ts`](workbench/useScaledWhileResizing.ts.md) | Keeps a drag smooth: a part of the workbench is only scaled while its place changes size, and laid out anew once on… |
| [`useWorkbenchNotice.ts`](workbench/useWorkbenchNotice.ts.md)         | Holds the single error notice a workbench shows when something beside the editor fails. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
- [`src/frontend/components/content/passages/`](../components/content/passages.md)
- [`src/frontend/components/content/pdf/`](../components/content/pdf.md)
- [`src/frontend/components/diagram/`](../components/diagram.md)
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
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/latex/`](latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReportNotice`](workbench/useWorkbenchNotice.ts.md#interface-ReportNotice) | type | ×3 | ×5 | Report what went wrong in `source`, null once its next attempt worked. | `src/frontend/features/workbench/useWorkbenchNotice.ts:7` |
| [`workbenchView`](workbench/snapWorkbenchView.tsx.md#interface-workbenchView) | constant | ×2 | ×2 |  | `src/frontend/features/workbench/snapWorkbenchView.tsx:12-21` |
| [`InsertIntoDocument`](workbench/InsertIntoDocument.tsx.md#interface-InsertIntoDocument) | function | ×1 | ×1 |  | `src/frontend/features/workbench/InsertIntoDocument.tsx:16-48` |
| [`LazyFileChat`](workbench/LazyWorkbench.ts.md#interface-LazyFileChat) | constant | ×1 | ×2 |  | `src/frontend/features/workbench/LazyWorkbench.ts:16-19` |
| [`LazyMarkdownWorkbench`](workbench/LazyWorkbench.ts.md#interface-LazyMarkdownWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:6-9` |
| [`LazyNotebookWorkbench`](workbench/LazyWorkbench.ts.md#interface-LazyNotebookWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:11-14` |
| [`Workbench`](workbench/Workbench.tsx.md#interface-Workbench) | function | ×1 | ×1 | One file, or the files of one LaTeX project: Neovim, the rendered pane and the chat, placed by `places`. The chat is… | `src/frontend/features/workbench/Workbench.tsx:102-180` |
| [`WorkbenchComments`](workbench/Workbench.tsx.md#interface-WorkbenchComments) | interface | ×1 | ×1 | The chat that takes the comments on the workbench's files. | `src/frontend/features/workbench/Workbench.tsx:59-64` |
| [`WorkbenchPane`](workbench/Workbench.tsx.md#interface-WorkbenchPane) | interface | ×1 | ×1 |  | `src/frontend/features/workbench/Workbench.tsx:40-56` |
| [`WorkbenchPlaces`](workbench/arrangement.ts.md#interface-WorkbenchPlaces) | interface | ×1 | ×1 |  | `src/frontend/features/workbench/arrangement.ts:106-110` |
| [`WorkbenchProps`](workbench/Workbench.tsx.md#interface-WorkbenchProps) | interface | ×1 | ×1 |  | `src/frontend/features/workbench/Workbench.tsx:73-96` |
| [`centered`](workbench/arrangement.ts.md#interface-centered) | function | ×1 | ×1 | `view` in the center, and beside it what there is room for. | `src/frontend/features/workbench/arrangement.ts:54-58` |
| [`usePreparedWorkbench`](workbench/usePreparedWorkbench.ts.md#interface-usePreparedWorkbench) | function | ×1 | ×1 | A stored document moves to disk, its new path goes to `onMoved`. Other paths of the same `sessionKey`, a rename or a… | `src/frontend/features/workbench/usePreparedWorkbench.ts:27-64` |
| [`useWorkbenchNotice`](workbench/useWorkbenchNotice.ts.md#interface-useWorkbenchNotice) | function | ×1 | ×1 | The latest notice wins. Reporting null clears it only when it came from the same source. | `src/frontend/features/workbench/useWorkbenchNotice.ts:15-21` |
| [`useWorkbenchPlaces`](workbench/arrangement.ts.md#interface-useWorkbenchPlaces) | function | ×1 | ×1 | The places of the document `documentKey` names. Another document, and one opened again after null, starts from… | `src/frontend/features/workbench/arrangement.ts:128-134` |

**`ReportNotice`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:7` · type · ×3 files · ×5 uses

```ts
export type ReportNotice
```

Report what went wrong in `source`, null once its next attempt worked.

**`workbenchView`** · `src/frontend/features/workbench/snapWorkbenchView.tsx:12-21` · constant · ×2 files · ×2 uses

```tsx
export const workbenchView
```

**`InsertIntoDocument`** · `src/frontend/features/workbench/InsertIntoDocument.tsx:16-48` · function · ×1 files · ×1 uses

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

**`Workbench`** · `src/frontend/features/workbench/Workbench.tsx:102-180` · function · ×1 files · ×1 uses

```tsx
export function Workbench({ path, project, onPathChange, onClose, renderPane, status, editorActions, notices, onSaved, quoteLanguage, onForwardSearch, originThread, isPaneDrawnLater = false, ...chatProps }: WorkbenchProps)
```

One file, or the files of one LaTeX project: Neovim, the rendered pane and the chat, placed by `places`.
The chat is linked to the project folder, else to the file.

**`WorkbenchComments`** · `src/frontend/features/workbench/Workbench.tsx:59-64` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchComments extends Pick<WorkbenchChatState, "submit">
```

The chat that takes the comments on the workbench's files.

**`WorkbenchPane`** · `src/frontend/features/workbench/Workbench.tsx:40-56` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchPane
```

**`WorkbenchPlaces`** · `src/frontend/features/workbench/arrangement.ts:106-110` · interface · ×1 files · ×1 uses

```ts
export interface WorkbenchPlaces
```

**`WorkbenchProps`** · `src/frontend/features/workbench/Workbench.tsx:73-96` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchProps extends WorkbenchChatProps
```

**`centered`** · `src/frontend/features/workbench/arrangement.ts:54-58` · function · ×1 files · ×1 uses

```ts
export function centered(view: CenterView, from: Arrangement): Arrangement
```

`view` in the center, and beside it what there is room for.

**`usePreparedWorkbench`** · `src/frontend/features/workbench/usePreparedWorkbench.ts:27-64` · function · ×1 files · ×1 uses

```ts
export function usePreparedWorkbench(path: string, onMoved: (path: string) => void, sessionKey?: string)
```

A stored document moves to disk, its new path goes to `onMoved`.
Other paths of the same `sessionKey`, a rename or a LaTeX buffer switch, stay ready.

**`useWorkbenchNotice`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:15-21` · function · ×1 files · ×1 uses

```ts
export function useWorkbenchNotice(): WorkbenchNoticeChannel
```

The latest notice wins. Reporting null clears it only when it came from the same source.

**`useWorkbenchPlaces`** · `src/frontend/features/workbench/arrangement.ts:128-134` · function · ×1 files · ×1 uses

```ts
export function useWorkbenchPlaces(documentKey: string | null): WorkbenchPlaces
```

The places of the document `documentKey` names. Another document, and one opened again after null, starts from `FIRST_ARRANGEMENT`.
