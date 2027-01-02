# `src/frontend/features/workbench/Workbench.tsx`

The desktop workspace for editing a LaTeX file or project: Neovim, the rendered result and an agent chat.

The base of the LaTeX workbench. The owner draws the rendered pane; this part runs the Neovim session, ties the chat to the file or project, and connects the two: quoting lines into the chat, and jumping between source and rendered spot.

Consumes:
- The Neovim editing session, which follows each open file on disk
- The chat of the file or project
- An owner that draws the rendered pane, follows path changes and holds the notice channel
- The Neovim setting and the save-before-leaving rules of `features/editor/openDocuments`

Provides:
- The rendered pane gets its layout, whether it is in view, actions to move or command Neovim, a way to save unsaved text, and the chat that takes comments on the files, including a question asked to a fork of its thread
- A jump from source to the rendered spot brings the pane back when the view hides it
- Unsaved text is saved before the document is taken out of its tab or window; a refused save shows a notice and keeps it there
- A changed Neovim setting takes effect only once the unsaved text is stored
- Cancels the `open_file` measurement when the text fails to load; the pane or Neovim ends it once drawn

Invariants:
- Files of one project share a single chat keyed by the project folder; without a project the chat belongs to the file
- Outside changes to an open file are merged by the backend into unsaved edits, whoever wrote them

Facts:
- The first path starts Neovim, a later one switches its buffer: the component must not be remounted per file
- The editor actions are null while Neovim is not enabled, so owners must handle that
- Focusing Neovim after the view hid it needs a synchronous render first, because a page takes focus only once it is laid out
- The thread the document was opened from (`originThread`) is passed to the chat, which shows it until the tab's item has a chat of its own

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/ui/pages.ts`](../../components/ui/pages.ts.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../editor/NeovimEditor.tsx.md)
- [`src/frontend/features/editor/neovimProtocol.ts`](../editor/neovimProtocol.ts.md)
- [`src/frontend/features/editor/openDocuments.ts`](../editor/openDocuments.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](../pi/ThreadAsk.tsx.md)
- [`src/frontend/features/workbench/DocumentFrame.tsx`](DocumentFrame.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchNotes.tsx`](WorkbenchNotes.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](WorkbenchSplit.tsx.md)
- [`src/frontend/features/workbench/quote.ts`](quote.ts.md)
- [`src/frontend/features/workbench/useWorkbenchNotice.ts`](useWorkbenchNotice.ts.md)
- [`src/frontend/hooks/useFileOpening.ts`](../../hooks/useFileOpening.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexComments.tsx`](../latex/LatexComments.tsx.md)
- [`src/frontend/features/latex/LatexWorkbench.tsx`](../latex/LatexWorkbench.tsx.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](InsertIntoDocument.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Workbench`](#interface-Workbench) | function | ×1 | ×1 | One file, or the files of one LaTeX project: the rendered pane or Neovim in the center, the chat on the right. It opens… | `src/frontend/features/workbench/Workbench.tsx:90-164` |
| [`WorkbenchComments`](#interface-WorkbenchComments) | interface | ×1 | ×1 | The chat that takes the comments on the workbench's files. | `src/frontend/features/workbench/Workbench.tsx:50-55` |
| [`WorkbenchEditorActions`](#interface-WorkbenchEditorActions) | interface | ×1 | ×1 | Refusals show in the workbench's notice. | `src/frontend/features/workbench/Workbench.tsx:30-37` |
| [`WorkbenchProps`](#interface-WorkbenchProps) | interface | ×1 | ×1 |  | `src/frontend/features/workbench/Workbench.tsx:64-84` |
| [`WorkbenchPane`](#interface-WorkbenchPane) | interface | ×0 | ×0 |  | `src/frontend/features/workbench/Workbench.tsx:39-47` |

<a id="interface-Workbench"></a>

**`Workbench`** · `src/frontend/features/workbench/Workbench.tsx:90-164` · function · ×1 files · ×1 uses

```tsx
export function Workbench({ path, project, onPathChange, renderPane, status, tools, notices, onSaved, quoteLanguage, onForwardSearch, originThread, ...chatProps }: WorkbenchProps)
```

One file, or the files of one LaTeX project: the rendered pane or Neovim in the center, the chat on the right. It opens on the rendered pane with the chat.
The chat is linked to the project folder, else to the file.

<a id="interface-WorkbenchComments"></a>

**`WorkbenchComments`** · `src/frontend/features/workbench/Workbench.tsx:50-55` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchComments extends Pick<WorkbenchChatState, "submit">
```

The chat that takes the comments on the workbench's files.

<a id="interface-WorkbenchEditorActions"></a>

**`WorkbenchEditorActions`** · `src/frontend/features/workbench/Workbench.tsx:30-37` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchEditorActions
```

Refusals show in the workbench's notice.

<a id="interface-WorkbenchProps"></a>

**`WorkbenchProps`** · `src/frontend/features/workbench/Workbench.tsx:64-84` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchProps extends WorkbenchChatProps
```

<a id="interface-WorkbenchPane"></a>

**`WorkbenchPane`** · `src/frontend/features/workbench/Workbench.tsx:39-47` · interface · ×0 files · ×0 uses

```tsx
export interface WorkbenchPane
```
