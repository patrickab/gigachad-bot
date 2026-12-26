# `src/frontend/features/editor/neovimProtocol.ts`

Defines the JSON messages between the browser and a Neovim session on the backend.

The browser's side of the contract with the backend's Neovim route: what the app may ask, what the session hook sends to run the terminal and which events a session reports to the app. The messages the session hook handles itself (save, clipboard read, yank, leave, exit) have no type here.

Consumes:
- The frame format documented in `src/backend/routes/neovim.py`

Provides:
- The rule which commands wait while the socket still connects
- Passing reported app events to the caller's handlers; other messages are left to the session hook

Invariants:
- Frames must match the backend route on both sides
- A new event type must be listed as an app event too, else it is not dispatched; the type checker enforces the entry

Facts:
- Lines are 1-based and columns are 0-based UTF-8 bytes
- Only opening and renaming wait for the connection; new text is not queued here because the session hook keeps the latest text per path itself
- An app event without a handler counts as handled

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imported by

- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](useWorkbenchEditor.ts.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](../workbench/InsertIntoDocument.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NeovimCommand`](#interface-NeovimCommand) | type | ×4 | ×6 | What the app asks of a running session. | `src/frontend/features/editor/neovimProtocol.ts:4-24` |
| [`NeovimEvent`](#interface-NeovimEvent) | type | ×1 | ×1 | What a session reports to the app. | `src/frontend/features/editor/neovimProtocol.ts:37-47` |
| [`NeovimEventHandlers`](#interface-NeovimEventHandlers) | type | ×1 | ×1 | One handler per event type, each optional. | `src/frontend/features/editor/neovimProtocol.ts:50` |
| [`NeovimSessionFrame`](#interface-NeovimSessionFrame) | type | ×1 | ×1 | Frames the session hook itself sends to keep the terminal running. | `src/frontend/features/editor/neovimProtocol.ts:27-34` |
| [`QUEUES_WHILE_CONNECTING`](#interface-QUEUES_WHILE_CONNECTING) | constant | ×1 | ×1 | Whether a command waits for the open frame while the socket connects, so a file opened or renamed meanwhile is not lost. | `src/frontend/features/editor/neovimProtocol.ts:53-64` |
| [`dispatchNeovimEvent`](#interface-dispatchNeovimEvent) | function | ×1 | ×1 | Hand `message` to its handler in `handlers` when it is an app event. False for any other message. | `src/frontend/features/editor/neovimProtocol.ts:77-83` |
| [`wireFrame`](#interface-wireFrame) | function | ×1 | ×1 | The frame `command` goes out as: `open_file` names no column for column 0 and neither without a line. | `src/frontend/features/editor/neovimProtocol.ts:69-74` |

<a id="interface-NeovimCommand"></a>

**`NeovimCommand`** · `src/frontend/features/editor/neovimProtocol.ts:4-24` · type · ×4 files · ×6 uses

```ts
export type NeovimCommand
```

What the app asks of a running session.

<a id="interface-NeovimEvent"></a>

**`NeovimEvent`** · `src/frontend/features/editor/neovimProtocol.ts:37-47` · type · ×1 files · ×1 uses

```ts
export type NeovimEvent
```

What a session reports to the app.

<a id="interface-NeovimEventHandlers"></a>

**`NeovimEventHandlers`** · `src/frontend/features/editor/neovimProtocol.ts:50` · type · ×1 files · ×1 uses

```ts
export type NeovimEventHandlers
```

One handler per event type, each optional.

<a id="interface-NeovimSessionFrame"></a>

**`NeovimSessionFrame`** · `src/frontend/features/editor/neovimProtocol.ts:27-34` · type · ×1 files · ×1 uses

```ts
export type NeovimSessionFrame
```

Frames the session hook itself sends to keep the terminal running.

<a id="interface-QUEUES_WHILE_CONNECTING"></a>

**`QUEUES_WHILE_CONNECTING`** · `src/frontend/features/editor/neovimProtocol.ts:53-64` · constant · ×1 files · ×1 uses

```ts
export const QUEUES_WHILE_CONNECTING: Record<NeovimCommand["type"], boolean>
```

Whether a command waits for the open frame while the socket connects, so a file opened or renamed meanwhile is not lost.

<a id="interface-dispatchNeovimEvent"></a>

**`dispatchNeovimEvent`** · `src/frontend/features/editor/neovimProtocol.ts:77-83` · function · ×1 files · ×1 uses

```ts
export function dispatchNeovimEvent(handlers: NeovimEventHandlers, message: { type: string }): boolean
```

Hand `message` to its handler in `handlers` when it is an app event. False for any other message.

<a id="interface-wireFrame"></a>

**`wireFrame`** · `src/frontend/features/editor/neovimProtocol.ts:69-74` · function · ×1 files · ×1 uses

```ts
export function wireFrame(command: NeovimCommand): NeovimCommand
```

The frame `command` goes out as: `open_file` names no column for column 0 and neither without a line.
