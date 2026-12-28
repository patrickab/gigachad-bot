# `src/frontend/features/editor/neovimProtocol.ts`

Defines the JSON messages between the browser and a Neovim session on the backend.

The browser's side of the contract with the backend's Neovim route: what the app may ask, what keeps the terminal running and every frame a session reports, among them the events handed on to the app.

Consumes:
- The frame format documented in `src/backend/routes/neovim.py`

Provides:
- The rule which commands wait while a session is being opened: opening, renaming and new text
- Passing a reported app event to the caller's handler for its type

Invariants:
- Frames must match the backend route on both sides
- The session treats a report type it does not handle itself as an app event

Facts:
- Lines are 1-based and columns are 0-based UTF-8 bytes

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imported by

- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/neovimSession.ts`](neovimSession.ts.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](useWorkbenchEditor.ts.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](../workbench/InsertIntoDocument.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NeovimCommand`](#interface-NeovimCommand) | type | ×5 | ×9 | What the app asks of a session. `open_file`, `renamed` and `set_content` wait while it is being opened, the others need… | `src/frontend/features/editor/neovimProtocol.ts:4-24` |
| [`NeovimEvent`](#interface-NeovimEvent) | type | ×2 | ×2 | What a session reports to the app. | `src/frontend/features/editor/neovimProtocol.ts:39-49` |
| [`NeovimEventHandlers`](#interface-NeovimEventHandlers) | type | ×1 | ×1 | One handler per event type, each optional. | `src/frontend/features/editor/neovimProtocol.ts:63` |
| [`NeovimReport`](#interface-NeovimReport) | type | ×1 | ×3 | Every frame of a session. `save` and `clipboard_read` are answered under their `id`. | `src/frontend/features/editor/neovimProtocol.ts:52-60` |
| [`NeovimSessionFrame`](#interface-NeovimSessionFrame) | type | ×1 | ×2 | Frames that keep the terminal itself running. | `src/frontend/features/editor/neovimProtocol.ts:29-36` |
| [`WAITS_FOR_OPEN`](#interface-WAITS_FOR_OPEN) | constant | ×1 | ×1 |  | `src/frontend/features/editor/neovimProtocol.ts:26` |
| [`dispatchNeovimEvent`](#interface-dispatchNeovimEvent) | function | ×1 | ×1 |  | `src/frontend/features/editor/neovimProtocol.ts:73-76` |
| [`wireFrame`](#interface-wireFrame) | function | ×1 | ×2 | The frame `command` goes out as: `open_file` names no column for column 0 and neither without a line. | `src/frontend/features/editor/neovimProtocol.ts:66-71` |

<a id="interface-NeovimCommand"></a>

**`NeovimCommand`** · `src/frontend/features/editor/neovimProtocol.ts:4-24` · type · ×5 files · ×9 uses

```ts
export type NeovimCommand
```

What the app asks of a session. `open_file`, `renamed` and `set_content` wait while it is being opened, the others need it open.

<a id="interface-NeovimEvent"></a>

**`NeovimEvent`** · `src/frontend/features/editor/neovimProtocol.ts:39-49` · type · ×2 files · ×2 uses

```ts
export type NeovimEvent
```

What a session reports to the app.

<a id="interface-NeovimEventHandlers"></a>

**`NeovimEventHandlers`** · `src/frontend/features/editor/neovimProtocol.ts:63` · type · ×1 files · ×1 uses

```ts
export type NeovimEventHandlers
```

One handler per event type, each optional.

<a id="interface-NeovimReport"></a>

**`NeovimReport`** · `src/frontend/features/editor/neovimProtocol.ts:52-60` · type · ×1 files · ×3 uses

```ts
export type NeovimReport
```

Every frame of a session. `save` and `clipboard_read` are answered under their `id`.

<a id="interface-NeovimSessionFrame"></a>

**`NeovimSessionFrame`** · `src/frontend/features/editor/neovimProtocol.ts:29-36` · type · ×1 files · ×2 uses

```ts
export type NeovimSessionFrame
```

Frames that keep the terminal itself running.

<a id="interface-WAITS_FOR_OPEN"></a>

**`WAITS_FOR_OPEN`** · `src/frontend/features/editor/neovimProtocol.ts:26` · constant · ×1 files · ×1 uses

```ts
export const WAITS_FOR_OPEN: ReadonlySet<NeovimCommand["type"]>
```

<a id="interface-dispatchNeovimEvent"></a>

**`dispatchNeovimEvent`** · `src/frontend/features/editor/neovimProtocol.ts:73-76` · function · ×1 files · ×1 uses

```ts
export function dispatchNeovimEvent(handlers: NeovimEventHandlers, event: NeovimEvent): void
```

<a id="interface-wireFrame"></a>

**`wireFrame`** · `src/frontend/features/editor/neovimProtocol.ts:66-71` · function · ×1 files · ×2 uses

```ts
export function wireFrame(command: NeovimCommand): NeovimCommand
```

The frame `command` goes out as: `open_file` names no column for column 0 and neither without a line.
