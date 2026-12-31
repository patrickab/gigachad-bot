# `src/frontend/features/editor/NeovimEditor.tsx`

Runs Neovim in the browser: a terminal connected to a Neovim process on the backend, plus its view.

The hook owns one backend Neovim session and the terminal that shows it; the component displays that terminal, or the stopped page over it. Text document editors and workbenches use it to edit files, handing over text, saves and commands. The socket protocol lives in `neovimSession.ts` and the xterm terminal in `neovimDisplay.ts`; this file joins the two to the caller.

Consumes:
- The backend Neovim session, which takes commands, reports events and asks for saves and clipboard text
- The terminal display that draws the session's output and passes keys and sizes back
- The clipboard helpers, which store a pasted screenshot in the image folder of the shown document: its LaTeX project's folder, or beside a Markdown file

Provides:
- Saving any buffer calls the caller's save with text, path and the stored text it was made from; the text it resolves to replaces the buffer if it differs
- A command reports whether the session took it, so callers can retry or show a refusal
- A document may be handed over with null content while it is read: the socket connects meanwhile and Neovim starts once the text is there
- Opening, renaming and new text handed over while the session opens are sent after the open frame
- Changed text is merged by the session into a buffer's unsaved edits; where both changed the same lines the changed text replaces the edit
- Quitting with exit code 0 calls the caller's quit; any other end shows a stopped page with a restart
- A yank in Neovim lands in the browser's clipboard, also on a page without https

Invariants:
- The session is bound to the document key: a new key or an unmount discards unsaved edits
- A new path under the same key renames the buffer and keeps the session

State:
- The session and the terminal display are created by the hook's effect, one per document key and restart
- The terminal's host element is kept outside React, so it can be detached and attached without ending the session

Facts:
- The socket does not wait for the terminal libraries or the text; the open frame waits for both, sent after the terminal is placed so Neovim starts in its final size
- The text, base and filename that start Neovim are those of the document when terminal and text are first both there; later text reaches it only as a command
- Refits are delayed until the size is quiet, since each resize redraws all of Neovim
- Shift+Enter and Ctrl+Enter are sent as keys of their own only for notebooks
- A clipboard with both plain text and a picture pastes as text: copied spreadsheet cells carry both

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/clipboardPaste.ts`](clipboardPaste.ts.md)
- [`src/frontend/features/editor/neovimDisplay.ts`](neovimDisplay.ts.md)
- [`src/frontend/features/editor/neovimProtocol.ts`](neovimProtocol.ts.md)
- [`src/frontend/features/editor/neovimSession.ts`](neovimSession.ts.md)
- [`src/frontend/features/editor/terminalSlot.ts`](terminalSlot.ts.md)
- [`src/frontend/lib/copyText.ts`](../../lib/copyText.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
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
| [`NeovimEditor`](#interface-NeovimEditor) | function | ×6 | ×6 | Show `terminal` here. Keys stop at this element, so app shortcuts never steal them. | `src/frontend/features/editor/NeovimEditor.tsx:168-181` |
| [`useNeovimTerminal`](#interface-useNeovimTerminal) | function | ×5 | ×5 | Run one backend Neovim session for `document`, its first buffer. | `src/frontend/features/editor/NeovimEditor.tsx:56-159` |
| [`NeovimSelection`](#interface-NeovimSelection) | type | ×2 | ×2 |  | `src/frontend/features/editor/NeovimEditor.tsx:34` |
| [`NeovimDocument`](#interface-NeovimDocument) | interface | ×1 | ×1 |  | `src/frontend/features/editor/NeovimEditor.tsx:21-32` |
| [`NeovimStatus`](#interface-NeovimStatus) | type | ×1 | ×1 |  | `src/frontend/features/editor/NeovimEditor.tsx:17-19` |
| [`NeovimStopped`](#interface-NeovimStopped) | function | ×1 | ×1 | Fills its positioned parent with one button and why Neovim is not running. | `src/frontend/features/editor/NeovimEditor.tsx:184-193` |

<a id="interface-NeovimEditor"></a>

**`NeovimEditor`** · `src/frontend/features/editor/NeovimEditor.tsx:168-181` · function · ×6 files · ×6 uses

```tsx
export function NeovimEditor({ terminal, status, onRestart, className }: {
  terminal: TerminalHandle | null
  status: NeovimStatus
  onRestart: () => void
  className?: string
})
```

Show `terminal` here. Keys stop at this element, so app shortcuts never steal them.

<a id="interface-useNeovimTerminal"></a>

**`useNeovimTerminal`** · `src/frontend/features/editor/NeovimEditor.tsx:56-159` · function · ×5 files · ×5 uses

```tsx
export function useNeovimTerminal(document: NeovimDocument | null, save: (text: string, path: string, base: string) => Promise<string>, onQuit: (restart: () => void) => void, options: NeovimOptions = {})
```

Run one backend Neovim session for `document`, its first buffer.

- The session lives until this unmounts, `document` becomes null or its key changes, also while no `NeovimEditor` shows it. All of these discard unsaved edits
- `:w` of any buffer calls `save`. `base` is the stored text `text` was made from; the buffer takes the resolved text, a rejection shows in Neovim and the edits stay unsaved
- `:q` calls `onQuit`, whose `restart` starts a fresh session
- `send` is false when the session did not take the command
- `unsaved` holds the text of each Markdown buffer with unsaved edits, by path
- `saveUnsaved(path)` saves that buffer like `:w` and rejects with the reason when the text was not stored. Without a session there is nothing to save

<a id="interface-NeovimSelection"></a>

**`NeovimSelection`** · `src/frontend/features/editor/NeovimEditor.tsx:34` · type · ×2 files · ×2 uses

```tsx
export type NeovimSelection
```

<a id="interface-NeovimDocument"></a>

**`NeovimDocument`** · `src/frontend/features/editor/NeovimEditor.tsx:21-32` · interface · ×1 files · ×1 uses

```tsx
export interface NeovimDocument
```

<a id="interface-NeovimStatus"></a>

**`NeovimStatus`** · `src/frontend/features/editor/NeovimEditor.tsx:17-19` · type · ×1 files · ×1 uses

```tsx
export type NeovimStatus
```

<a id="interface-NeovimStopped"></a>

**`NeovimStopped`** · `src/frontend/features/editor/NeovimEditor.tsx:184-193` · function · ×1 files · ×1 uses

```tsx
export function NeovimStopped({ message, action, onAction }: { message?: string; action: string; onAction: () => void })
```

Fills its positioned parent with one button and why Neovim is not running.
