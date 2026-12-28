# `src/frontend/features/editor/neovimDisplay.ts`

The xterm terminal that shows a Neovim session: draws its output, resizes without flicker, follows the app's theme and…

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
| [`NeovimDisplay`](#interface-NeovimDisplay) | interface | ×1 | ×1 |  | `src/frontend/features/editor/neovimDisplay.ts:38-47` |
| [`createNeovimDisplay`](#interface-createNeovimDisplay) | function | ×1 | ×1 |  | `src/frontend/features/editor/neovimDisplay.ts:59-146` |
| [`loadTerminalLibraries`](#interface-loadTerminalLibraries) | function | ×1 | ×1 |  | `src/frontend/features/editor/neovimDisplay.ts:19-22` |

<a id="interface-NeovimDisplay"></a>

**`NeovimDisplay`** · `src/frontend/features/editor/neovimDisplay.ts:38-47` · interface · ×1 files · ×1 uses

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
