# `src/frontend/features/editor/neovimSession.ts`

One live Neovim session in the browser: its socket to the backend and the commands waiting for it.

The app has to be able to ask Neovim for things before the session has finished opening, so a session takes such commands from the start and sends them when it can. The Neovim editor hook creates one per document and restart, and wires its output, saves and clipboard reads to the terminal and the file.

Consumes:
- The backend's Neovim WebSocket and the frames of `neovimProtocol.ts`
- The shared rule for a save refused because the file is gone

Provides:
- Connecting the socket and starting Neovim are separate steps in either order of completion; the open frame goes out once both the socket is open and it was asked for
- Commands that may wait (open a file, rename, new text) are sent in order after the open frame; the others, keys and resizes are refused or dropped until then
- Saves asked for by the app are answered with why they failed, also when the session closes or the connection breaks
- A `:w` of a file that is gone is refused once and writes it anew when repeated; a save the app asked for never brings it back, and its refusal asks the user to click into the text and type `:w` twice

Invariants:
- Waiting commands keep their order, because a text sent before a rename must reach the buffer under its old path
- Only texts of the same file directly after each other are reduced to the latest one
- The open frame is the first frame sent: the backend closes a socket whose first frame is another

State:
- The waiting queue, the asked-for open frame and whether it was sent, the last sent size and background, the saves under way and the files whose `:w` was refused as gone, per session object

Facts:
- A Neovim save counts as asked for by the app while such a request for its path is under way
- The request to type `:w` twice is part of the refusal's text because the app shows it as plain text; twice, as the user's first `:w` of a gone file is refused too
- The open frame is built when it is sent, so it carries the terminal's size of that moment
- The waiting queue is not carried over to a new session: after a restart `useWorkbenchEditor.ts` shows the front file again itself

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/neovimProtocol.ts`](neovimProtocol.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/neovimDisplay.ts`](neovimDisplay.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NeovimSession`](#interface-NeovimSession) | interface | ×1 | ×1 |  | `src/frontend/features/editor/neovimSession.ts:31-46` |
| [`TerminalSize`](#interface-TerminalSize) | interface | ×1 | ×3 |  | `src/frontend/features/editor/neovimSession.ts:7` |
| [`createNeovimSession`](#interface-createNeovimSession) | function | ×1 | ×1 | A session that is being opened: commands that may wait are sent in order once it is open, and never reach another… | `src/frontend/features/editor/neovimSession.ts:49-186` |
| [`NeovimSessionHandlers`](#interface-NeovimSessionHandlers) | interface | ×0 | ×0 |  | `src/frontend/features/editor/neovimSession.ts:14-29` |

<a id="interface-NeovimSession"></a>

**`NeovimSession`** · `src/frontend/features/editor/neovimSession.ts:31-46` · interface · ×1 files · ×1 uses

```ts
export interface NeovimSession
```

<a id="interface-TerminalSize"></a>

**`TerminalSize`** · `src/frontend/features/editor/neovimSession.ts:7` · interface · ×1 files · ×3 uses

```ts
export interface TerminalSize
```

<a id="interface-createNeovimSession"></a>

**`createNeovimSession`** · `src/frontend/features/editor/neovimSession.ts:49-186` · function · ×1 files · ×1 uses

```ts
export function createNeovimSession(): NeovimSession
```

A session that is being opened: commands that may wait are sent in order once it is open, and never reach another session.

<a id="interface-NeovimSessionHandlers"></a>

**`NeovimSessionHandlers`** · `src/frontend/features/editor/neovimSession.ts:14-29` · interface · ×0 files · ×0 uses

```ts
export interface NeovimSessionHandlers
```
