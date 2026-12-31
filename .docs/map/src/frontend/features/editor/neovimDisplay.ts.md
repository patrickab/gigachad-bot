# `src/frontend/features/editor/neovimDisplay.ts`

The browser terminal that shows a Neovim session and passes keys and size changes to it.

Consumes:
- xterm with its fit and WebGL add-ons, loaded on demand
- The terminal theme read from the surrounding element
- Neovim wrapping each redraw in synchronized output (DEC mode 2026)

Provides:
- A resize without flicker: Neovim redraws first while its output is held, for at most 500 ms, then xterm resizes
- Follows the app's theme and reports whether the background is light
- With `hasCellKeys`, Shift+Enter and Ctrl+Enter are sent as keys of their own
- Focus can be given back to what surrounds the terminal

State:
- The terminal and a pending resize, per display, until `dispose`

Facts:
- The end of a redraw is detected also when its marker is split between two output chunks
- Neovim is told the background because its own startup query can run before the terminal's slot has its colours
- While not connected, the terminal resizes on its own without waiting

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/neovimSession.ts`](neovimSession.ts.md)
- [`src/frontend/features/editor/terminalSlot.ts`](terminalSlot.ts.md)
- [`src/frontend/features/editor/terminalTheme.ts`](terminalTheme.ts.md)
- [`src/frontend/lib/retryImport.ts`](../../lib/retryImport.ts.md)

## Imported by

- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NeovimDisplay`](#interface-NeovimDisplay) | interface | ×1 | ×2 |  | `src/frontend/features/editor/neovimDisplay.ts:38-47` |
| [`createNeovimDisplay`](#interface-createNeovimDisplay) | function | ×1 | ×1 |  | `src/frontend/features/editor/neovimDisplay.ts:59-146` |
| [`loadTerminalLibraries`](#interface-loadTerminalLibraries) | function | ×1 | ×1 |  | `src/frontend/features/editor/neovimDisplay.ts:19-22` |

<a id="interface-NeovimDisplay"></a>

**`NeovimDisplay`** · `src/frontend/features/editor/neovimDisplay.ts:38-47` · interface · ×1 files · ×2 uses

```ts
export interface NeovimDisplay
```

<a id="interface-createNeovimDisplay"></a>

**`createNeovimDisplay`** · `src/frontend/features/editor/neovimDisplay.ts:59-146` · function · ×1 files · ×1 uses

```ts
export function createNeovimDisplay({ Terminal, FitAddon, WebglAddon }: TerminalLibraries, { isConnected, hasCellKeys, onInput, onResize, onBackground, onRedrawn }: NeovimDisplayOptions): NeovimDisplay
```

<a id="interface-loadTerminalLibraries"></a>

**`loadTerminalLibraries`** · `src/frontend/features/editor/neovimDisplay.ts:19-22` · function · ×1 files · ×1 uses

```ts
export async function loadTerminalLibraries()
```
