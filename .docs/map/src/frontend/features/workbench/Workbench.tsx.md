# `src/frontend/features/workbench/Workbench.tsx`

The desktop workspace for editing a file or LaTeX project: Neovim, the rendered result and an agent chat.

The common base of the Markdown and LaTeX editing views. The owner draws the rendered pane; this part runs the Neovim session, ties the chat to the file or project, and connects the three: quoting lines into the chat, and jumping between source and rendered spot.

Consumes:
- The Neovim editing session, which follows each open file on disk
- An owner that draws the rendered pane, follows path changes and holds the notice channel

Provides:
- The rendered pane gets the text Neovim and the disk last agreed on, a way to read the file again without waiting for its change event, and actions to move or command Neovim
- A jump from source to the rendered spot brings the pane back when the view hides it
- Ends `open_file` once the text is loaded and Neovim is not in view (Neovim ends it itself), and cancels it on a failed load

Invariants:
- Files of one project share a single chat keyed by the project folder; without a project the chat belongs to the file
- Outside changes to an open file are merged by the backend into unsaved edits, whoever wrote them
- An owner whose pane draws after the text (a built PDF) sets `isPaneDrawnLater` and ends `open_file` itself

Facts:
- The first path starts Neovim, a later one switches its buffer: the component must not be remounted per file
- The editor actions are null while Neovim is not enabled, so owners must handle that
- Focusing Neovim after the view hid it needs a synchronous render first, because a page takes focus only once it is laid out

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../editor/NeovimEditor.tsx.md)
- [`src/frontend/features/editor/neovimProtocol.ts`](../editor/neovimProtocol.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](../pi/ThreadAsk.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](WorkbenchSplit.tsx.md)
- [`src/frontend/features/workbench/pages.ts`](pages.ts.md)
- [`src/frontend/features/workbench/quote.ts`](quote.ts.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](snapWorkbenchView.tsx.md)
- [`src/frontend/features/workbench/useWorkbenchNotice.ts`](useWorkbenchNotice.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexComments.tsx`](../latex/LatexComments.tsx.md)
- [`src/frontend/features/latex/LatexWorkbench.tsx`](../latex/LatexWorkbench.tsx.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](InsertIntoDocument.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Workbench`](#interface-Workbench) | function | ×2 | ×2 | One file, or the files of one LaTeX project, as an Overleaf-like workspace: Neovim on the left, the rendered file in… | `src/frontend/features/workbench/Workbench.tsx:115-190` |
| [`WorkbenchPane`](#interface-WorkbenchPane) | interface | ×2 | ×2 | What the rendered pane draws from: where it sits, the synced text, why it could not load, and what it may do to Neovim. | `src/frontend/features/workbench/Workbench.tsx:41-58` |
| [`WorkbenchProps`](#interface-WorkbenchProps) | interface | ×2 | ×2 |  | `src/frontend/features/workbench/Workbench.tsx:76-100` |
| [`WorkbenchComments`](#interface-WorkbenchComments) | interface | ×1 | ×1 | Where the comments on the workbench's files go: its chat. | `src/frontend/features/workbench/Workbench.tsx:61-66` |
| [`WorkbenchEditorActions`](#interface-WorkbenchEditorActions) | interface | ×1 | ×1 | What the rendered pane and the `center` controls may do to Neovim. Refusals show in the workbench's notice. | `src/frontend/features/workbench/Workbench.tsx:32-38` |

<a id="interface-Workbench"></a>

**`Workbench`** · `src/frontend/features/workbench/Workbench.tsx:115-190` · function · ×2 files · ×2 uses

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

<a id="interface-WorkbenchPane"></a>

**`WorkbenchPane`** · `src/frontend/features/workbench/Workbench.tsx:41-58` · interface · ×2 files · ×2 uses

```tsx
export interface WorkbenchPane
```

What the rendered pane draws from: where it sits, the synced text, why it could not load, and what it may do to Neovim.

<a id="interface-WorkbenchProps"></a>

**`WorkbenchProps`** · `src/frontend/features/workbench/Workbench.tsx:76-100` · interface · ×2 files · ×2 uses

```tsx
export interface WorkbenchProps extends WorkbenchChatProps
```

<a id="interface-WorkbenchComments"></a>

**`WorkbenchComments`** · `src/frontend/features/workbench/Workbench.tsx:61-66` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchComments extends Pick<WorkbenchChatState, "submit">
```

Where the comments on the workbench's files go: its chat.

<a id="interface-WorkbenchEditorActions"></a>

**`WorkbenchEditorActions`** · `src/frontend/features/workbench/Workbench.tsx:32-38` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchEditorActions
```

What the rendered pane and the `center` controls may do to Neovim. Refusals show in the workbench's notice.
