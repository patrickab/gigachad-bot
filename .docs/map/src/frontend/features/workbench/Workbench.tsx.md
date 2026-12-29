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
- The pane also gets Neovim's unsaved text of a Markdown file with ways to edit and save it, passage highlighting, and the chat that takes comments on the file

Invariants:
- Files of one project share a single chat keyed by the project folder; without a project the chat belongs to the file
- Outside changes to an open file are merged by the backend into unsaved edits, whoever wrote them
- An owner whose pane draws after the text (a built PDF) sets `isPaneDrawnLater` and ends `open_file` itself

Facts:
- The first path starts Neovim, a later one switches its buffer: the component must not be remounted per file
- The editor actions are null while Neovim is not enabled, so owners must handle that
- Focusing Neovim after the view hid it needs a synchronous render first, because a page takes focus only once it is laid out
- The thread the document was opened from (`originThread`) is its chat until the tab's item shows its own; the backend links it to the file once the chat opens, in the drawer or when the document is floated out of the tab

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/ui/pages.ts`](../../components/ui/pages.ts.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../editor/NeovimEditor.tsx.md)
- [`src/frontend/features/editor/neovimProtocol.ts`](../editor/neovimProtocol.ts.md)
- [`src/frontend/features/editor/openDocuments.ts`](../editor/openDocuments.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](../editor/useWorkbenchEditor.ts.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](../pi/ThreadAsk.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](WorkbenchSplit.tsx.md)
- [`src/frontend/features/workbench/arrangement.ts`](arrangement.ts.md)
- [`src/frontend/features/workbench/quote.ts`](quote.ts.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](snapWorkbenchView.tsx.md)
- [`src/frontend/features/workbench/useWorkbenchNotice.ts`](useWorkbenchNotice.ts.md)
- [`src/frontend/hooks/useFileOpening.ts`](../../hooks/useFileOpening.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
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
| [`Workbench`](#interface-Workbench) | function | ×2 | ×2 | One file, or the files of one LaTeX project: Neovim, the rendered pane and the chat, placed by `places`. The chat is… | `src/frontend/features/workbench/Workbench.tsx:102-180` |
| [`WorkbenchPane`](#interface-WorkbenchPane) | interface | ×2 | ×2 |  | `src/frontend/features/workbench/Workbench.tsx:40-56` |
| [`WorkbenchProps`](#interface-WorkbenchProps) | interface | ×2 | ×2 |  | `src/frontend/features/workbench/Workbench.tsx:73-96` |
| [`WorkbenchComments`](#interface-WorkbenchComments) | interface | ×1 | ×1 | The chat that takes the comments on the workbench's files. | `src/frontend/features/workbench/Workbench.tsx:59-64` |
| [`WorkbenchEditorActions`](#interface-WorkbenchEditorActions) | interface | ×1 | ×1 | Refusals show in the workbench's notice. | `src/frontend/features/workbench/Workbench.tsx:32-38` |

<a id="interface-Workbench"></a>

**`Workbench`** · `src/frontend/features/workbench/Workbench.tsx:102-180` · function · ×2 files · ×2 uses

```tsx
export function Workbench({ path, project, onPathChange, onClose, renderPane, status, editorActions, notices, onSaved, quoteLanguage, onForwardSearch, originThread, isPaneDrawnLater = false, ...chatProps }: WorkbenchProps)
```

One file, or the files of one LaTeX project: Neovim, the rendered pane and the chat, placed by `places`.
The chat is linked to the project folder, else to the file.

<a id="interface-WorkbenchPane"></a>

**`WorkbenchPane`** · `src/frontend/features/workbench/Workbench.tsx:40-56` · interface · ×2 files · ×2 uses

```tsx
export interface WorkbenchPane
```

<a id="interface-WorkbenchProps"></a>

**`WorkbenchProps`** · `src/frontend/features/workbench/Workbench.tsx:73-96` · interface · ×2 files · ×2 uses

```tsx
export interface WorkbenchProps extends WorkbenchChatProps
```

<a id="interface-WorkbenchComments"></a>

**`WorkbenchComments`** · `src/frontend/features/workbench/Workbench.tsx:59-64` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchComments extends Pick<WorkbenchChatState, "submit">
```

The chat that takes the comments on the workbench's files.

<a id="interface-WorkbenchEditorActions"></a>

**`WorkbenchEditorActions`** · `src/frontend/features/workbench/Workbench.tsx:32-38` · interface · ×1 files · ×1 uses

```tsx
export interface WorkbenchEditorActions
```

Refusals show in the workbench's notice.
