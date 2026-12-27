# `src/frontend/features/editor/NeovimEditor.tsx`

Runs Neovim in the browser: a terminal connected to a Neovim process on the backend, plus its view.

The hook owns one backend Neovim session and the terminal that shows it; the component displays that terminal, or the stopped page over it. Text document editors and workbenches use it to edit files, handing over text, saves and commands. The socket is opened directly, outside the app's data layer, because it is an interactive terminal.

Consumes:
- The backend's Neovim session socket: binary frames are terminal output and keys, text frames are JSON messages
- The clipboard helpers, which store a pasted screenshot in the image folder of the shown document: its LaTeX project's folder, or beside a Markdown file

Provides:
- Saving any buffer calls the caller's save with text, path and the stored text it was made from; the text it resolves to replaces the buffer if it differs
- A command reports whether the session took it, so callers can retry or show a refusal
- Text handed over while the session opens is kept per path, the latest wins, and sent after the open frame
- Changed text is merged by the session into a buffer's unsaved edits; where both changed the same lines the changed text replaces the edit
- Quitting with exit code 0 calls the caller's quit; any other end shows a stopped page with a restart
- A yank in Neovim lands in the browser's clipboard, also on a page without https

Invariants:
- The session is bound to the document key: a new key or an unmount discards unsaved edits
- A new path under the same key renames the buffer and keeps the session
- The open frame must be the first one sent; queued commands follow it

State:
- The terminal, its socket and pending resize live in the hook's effect, one per document key and restart
- The terminal's host element is kept outside React, so it can be detached and attached without ending the session

Facts:
- A resize swaps in one frame: Neovim redraws for the new size first, its output is held until the end of its synchronized redraw or a timeout, and only then the terminal resizes
- Refits are delayed until the size is quiet, since each resize redraws all of Neovim
- Shift+Enter and Ctrl+Enter are sent as kitty keyboard sequences for notebooks, because xterm sends a plain Enter for both
- A clipboard with both plain text and a picture pastes as text: copied spreadsheet cells carry both
- Light or dark background is sent by the app, since Neovim's own startup query races the slot's styling
- Image pastes are captured on the host element, before xterm's own paste handler

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/clipboardPaste.ts`](clipboardPaste.ts.md)
- [`src/frontend/features/editor/neovimProtocol.ts`](neovimProtocol.ts.md)
- [`src/frontend/features/editor/terminalSlot.ts`](terminalSlot.ts.md)
- [`src/frontend/features/editor/terminalTheme.ts`](terminalTheme.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/copyText.ts`](../../lib/copyText.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/retryImport.ts`](../../lib/retryImport.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/preview/NeovimAttachment.tsx`](../conversation/preview/NeovimAttachment.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](diff/DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](diff/useDiffNeovim.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](useWorkbenchEditor.ts.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../workbench/NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)
- [`src/frontend/features/workbench/quote.ts`](../workbench/quote.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NeovimEditor`](#interface-NeovimEditor) | function | ×6 | ×6 | Show `terminal` here. Keys stop at this element, so app shortcuts never steal them. | `src/frontend/features/editor/NeovimEditor.tsx:358-371` |
| [`useNeovimTerminal`](#interface-useNeovimTerminal) | function | ×5 | ×5 | Run one backend Neovim session for `document`, which is its first buffer. | `src/frontend/features/editor/NeovimEditor.tsx:103-349` |
| [`NeovimSelection`](#interface-NeovimSelection) | type | ×2 | ×2 | Lines picked in visual mode with the ask keymap, 1-based and inclusive, `text` is those full lines of the file at… | `src/frontend/features/editor/NeovimEditor.tsx:50` |
| [`NeovimDocument`](#interface-NeovimDocument) | interface | ×1 | ×1 |  | `src/frontend/features/editor/NeovimEditor.tsx:37-47` |
| [`NeovimStatus`](#interface-NeovimStatus) | type | ×1 | ×1 |  | `src/frontend/features/editor/NeovimEditor.tsx:33-35` |
| [`NeovimStopped`](#interface-NeovimStopped) | function | ×1 | ×1 | Neovim's stopped page: an optional `message` over one button, filling its positioned parent. | `src/frontend/features/editor/NeovimEditor.tsx:374-383` |
| [`NeovimTerminal`](#interface-NeovimTerminal) | type | ×1 | ×1 |  | `src/frontend/features/editor/NeovimEditor.tsx:31` |

<a id="interface-NeovimEditor"></a>

**`NeovimEditor`** · `src/frontend/features/editor/NeovimEditor.tsx:358-371` · function · ×6 files · ×6 uses

```tsx
export function NeovimEditor({ terminal, status, onRestart, className }: {
  terminal: NeovimTerminal | null
  status: NeovimStatus
  onRestart: () => void
  className?: string
})
```

Show `terminal` here. Keys stop at this element, so app shortcuts never steal them.

<a id="interface-useNeovimTerminal"></a>

**`useNeovimTerminal`** · `src/frontend/features/editor/NeovimEditor.tsx:103-349` · function · ×5 files · ×5 uses

```tsx
export function useNeovimTerminal(document: NeovimDocument | null, save: (text: string, path: string, base: string) => Promise<string>, onQuit: (restart: () => void) => void, options: NeovimOptions = {})
```

Run one backend Neovim session for `document`, which is its first buffer.

- `:w` of any buffer calls `save(text, path, base)`, whose resolved text replaces that buffer if it differs. `base` is the stored text `text` was made from, to save over
- Yanks (`y`) and deletes (`x`, `d`, `c`) are copied to the browser clipboard
- Esc in normal mode gives focus back to the app (`leave`): the closest focusable element around the terminal, else the page
- `:q` with exit code 0 calls `onQuit`, whose `restart` starts a fresh session for an owner that stays mounted
- `send(command)` sends a `NeovimCommand`, true when the session took it, false without a session
  - `open_file` shows the buffer of another file, loading it from disk when it is not open yet. With `line` the cursor goes to that 1-based line and 0-based UTF-8 byte `column` (0 without one), also when the file is already shown. The buffer shown before
    stays loaded with its unsaved edits, nothing is saved. Sent while the session connects it waits for the socket
  - `set_content` hands text that is already on disk to the buffer of `path`, hidden or shown. While the session is opening the latest text per path waits for the open frame
    - An unmodified buffer is replaced (one undo step) and stays unmodified
    - A modified buffer gets the text merged into its unsaved edits, the agent's lines win where both changed, and stays modified
  - `edit_content` puts an edit made from a text with unsaved edits into the buffer, unsaved like them. False while the session is not open
  - `renamed` renames the buffer of `from` (kept while connecting too), keeping its text and unsaved edits. A changed `document.path` under the same `key` renames the buffer of the previous path
  - `insert_lines` inserts lines below the cursor of the shown buffer, `insert_frame` a Beamer frame after the frame under the cursor (at the cursor outside one), cursor on its title. Both false while the session is not open
- Neovim's `p` and `"+p` ask the browser clipboard (`clipboard_read`). A screenshot is stored in the image folder next to the shown LaTeX or Markdown file and pasted as its reference, text as text, a failure is shown in Neovim. Ctrl+Shift+V of a screenshot is stored the same way and sent as `insert_image` with its placeholder path, filling an `example-image` placeholder on the cursor line
- Unmounting or a new `document.key` discards unsaved edits
- A `notebook` document's buffer is virtual (never read from or written to disk), `:w` still calls `save`. Shift+Enter and Ctrl+Enter are sent as `<S-CR>` and `<C-CR>`, the cell they ran arrives as `run_cell`
- `unsaved` holds the text of each Markdown buffer that has unsaved edits, by path, following the typing. Empty without a session
- `saveUnsaved(path)` saves that buffer like `:w`. It rejects with the reason when the text was not stored, without a session there is nothing to save
- App events (`NeovimEvent`) go to their handler in `options.on`

<a id="interface-NeovimSelection"></a>

**`NeovimSelection`** · `src/frontend/features/editor/NeovimEditor.tsx:50` · type · ×2 files · ×2 uses

```tsx
export type NeovimSelection
```

Lines picked in visual mode with the ask keymap, 1-based and inclusive, `text` is those full lines of the file at `path`.

<a id="interface-NeovimDocument"></a>

**`NeovimDocument`** · `src/frontend/features/editor/NeovimEditor.tsx:37-47` · interface · ×1 files · ×1 uses

```tsx
export interface NeovimDocument
```

<a id="interface-NeovimStatus"></a>

**`NeovimStatus`** · `src/frontend/features/editor/NeovimEditor.tsx:33-35` · type · ×1 files · ×1 uses

```tsx
export type NeovimStatus
```

<a id="interface-NeovimStopped"></a>

**`NeovimStopped`** · `src/frontend/features/editor/NeovimEditor.tsx:374-383` · function · ×1 files · ×1 uses

```tsx
export function NeovimStopped({ message, action, onAction }: { message?: string; action: string; onAction: () => void })
```

Neovim's stopped page: an optional `message` over one button, filling its positioned parent.

<a id="interface-NeovimTerminal"></a>

**`NeovimTerminal`** · `src/frontend/features/editor/NeovimEditor.tsx:31` · type · ×1 files · ×1 uses

```tsx
export type NeovimTerminal
```
