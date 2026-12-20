# `src/frontend/features/workbench`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`DocumentChat.tsx`](workbench/DocumentChat.tsx.md)               | The chat panel of a workbench file or viewed file: the docked `ThreadView` of the file's thread below a header holding… |
| [`FileChat.tsx`](workbench/FileChat.tsx.md)                       | The chat of a file its owner only views (a PDF, a canvas): the file is prepared, then its thread shows in… |
| [`LazyWorkbench.ts`](workbench/LazyWorkbench.ts.md)               | ? |
| [`MarkdownWorkbench.tsx`](workbench/MarkdownWorkbench.tsx.md)     | ? |
| [`NotebookWorkbench.tsx`](workbench/NotebookWorkbench.tsx.md)     | ? |
| [`Workbench.tsx`](workbench/Workbench.tsx.md)                     | ? |
| [`WorkbenchChat.tsx`](workbench/WorkbenchChat.tsx.md)             | A workbench's chat drawer: its thread (`useDocumentChat`, opened only while the drawer is open) and quotes into the… |
| [`WorkbenchFrame.tsx`](workbench/WorkbenchFrame.tsx.md)           | ? |
| [`WorkbenchSplit.tsx`](workbench/WorkbenchSplit.tsx.md)           | ? |
| [`fileLead.ts`](workbench/fileLead.ts.md)                         | The lead lines that name a workbench chat's file to its thread, and their removal from chat titles (`useDocumentChat`,… |
| [`pages.ts`](workbench/pages.ts.md)                               | The pages of the split view, the one source of their look. |
| [`quote.ts`](workbench/quote.ts.md)                               | ? |
| [`useDocumentChat.ts`](workbench/useDocumentChat.ts.md)           | One file's chat as an agent thread (contract workbench-chat): which thread shows, the lead its first prompt owes, PDF… |
| [`usePreparedWorkbench.ts`](workbench/usePreparedWorkbench.ts.md) | Prepares workbench files on disk, asking the backend once per item across double effects and remounts. |
| [`useWorkbenchNotice.ts`](workbench/useWorkbenchNotice.ts.md)     | ? |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/pdf/`](../components/content/pdf.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/notebook/`](notebook.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/latex/`](latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyFileChat`](workbench/LazyWorkbench.ts.md#interface-LazyFileChat) | constant | ×1 | ×2 |  | `src/frontend/features/workbench/LazyWorkbench.ts:16-19` |
| [`LazyMarkdownWorkbench`](workbench/LazyWorkbench.ts.md#interface-LazyMarkdownWorkbench) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the workbench kinds and the file chat in the start… | `src/frontend/features/workbench/LazyWorkbench.ts:6-9` |
| [`LazyNotebookWorkbench`](workbench/LazyWorkbench.ts.md#interface-LazyNotebookWorkbench) | constant | ×1 | ×1 |  | `src/frontend/features/workbench/LazyWorkbench.ts:11-14` |
| [`ReportNotice`](workbench/useWorkbenchNotice.ts.md#interface-ReportNotice) | type | ×1 | ×3 | Report what went wrong in `source`, null once its next attempt worked. | `src/frontend/features/workbench/useWorkbenchNotice.ts:6` |
| [`Workbench`](workbench/Workbench.tsx.md#interface-Workbench) | function | ×1 | ×1 | One file, or the files of one LaTeX project, as an Overleaf-like workspace: Neovim on the left, the rendered file in… | `src/frontend/features/workbench/Workbench.tsx:86-141` |
| [`WorkbenchProps`](workbench/Workbench.tsx.md#interface-WorkbenchProps) | interface | ×1 | ×1 |  | `src/frontend/features/workbench/Workbench.tsx:51-73` |
| [`canvasLead`](workbench/fileLead.ts.md#interface-canvasLead) | function | ×1 | ×1 | The line that names canvas `key` to a new session: its file name. The session sees the canvas through screenshots only. | `src/frontend/features/workbench/fileLead.ts:16-18` |
| [`usePreparedWorkbench`](workbench/usePreparedWorkbench.ts.md#interface-usePreparedWorkbench) | function | ×1 | ×1 | Get the workbench item at `path` ready before it mounts: a stored document moves to disk, its new path goes to… | `src/frontend/features/workbench/usePreparedWorkbench.ts:39-76` |
| [`useWorkbenchNotice`](workbench/useWorkbenchNotice.ts.md#interface-useWorkbenchNotice) | function | ×1 | ×1 | The notice channel of one workbench, shown in its top bar's status. | `src/frontend/features/workbench/useWorkbenchNotice.ts:21-27` |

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

**`ReportNotice`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:6` · type · ×1 files · ×3 uses

```ts
export type ReportNotice
```

Report what went wrong in `source`, null once its next attempt worked.

**`Workbench`** · `src/frontend/features/workbench/Workbench.tsx:86-141` · function · ×1 files · ×1 uses

```tsx
export function Workbench({ path, project, onPathChange, onClose, renderPane, status, center, notices, onSaved, quoteLanguage, onForwardSearch, ...chatProps }: WorkbenchProps)
```

One file, or the files of one LaTeX project, as an Overleaf-like workspace: Neovim on the left, the rendered file in the middle, the Pi chat in a drawer on the right.

- Every open file follows its file on disk, whoever writes it (the chat, another agent, a terminal, another device): a change is read and handed to Neovim, the backend merges it into unsaved edits
- Visual-mode `<leader>a` in Neovim quotes the selected lines into the chat draft, opening the drawer if it is closed
- Normal-mode `<leader>v` in a `.tex` buffer goes to `onForwardSearch` with its file and cursor line
- The chat's session is linked to the project folder, else to the file. The backend picks its folder, its first message names the project (`Project: <folder>, root: <root>`) or the file (`File: <path>`)
- A pasted image is stored in `imgs/` next to the shown file and pasted as its reference, Ctrl+Shift+V fills an `example-image` placeholder on the cursor line with it
- The top bar's status renders into its `workbenchStatus` slot, `center` into its `center` slot while Neovim is enabled
- One notice in the status says why the latest thing beside the editor did not work, the owner's and the editor's alike

**`WorkbenchProps`** · `src/frontend/features/workbench/Workbench.tsx:51-73` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchProps extends WorkbenchChatProps
```

**`canvasLead`** · `src/frontend/features/workbench/fileLead.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function canvasLead(key: string): string
```

The line that names canvas `key` to a new session: its file name. The session sees the canvas through screenshots only.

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
