# `src/frontend/features/editor/terminalSlot.ts`

Places a running terminal in the page: attaches, focuses, resizes and recolours it, shared by Neovim and shell.

A terminal lives longer than the React component showing it. This file defines the handle both terminals offer and the slot that shows one, so hiding or moving the view does not end the session.

Consumes:
- A terminal handle whose host element is kept outside React
- The app theme's name, whose change triggers a repaint

Provides:
- Key presses stop at the slot, so app shortcuts listening behind it do not get them; shortcuts in the window's capture phase run before it and must skip terminals themselves, which the desktop app's zoom keys do not
- The socket close code of a session the account may not open
- Opening the terminal once its host has a size

Invariants:
- A terminal must not be opened in a hidden host: xterm measures its cells on open

Facts:
- The font is the computed one, since canvas cannot resolve CSS variables
- WebGL drawing joins box borders; without WebGL2 or after a lost context the DOM renderer is used
- The refit delay is optional: Neovim passes one, the shell refits at once

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/terminalTheme.ts`](terminalTheme.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/usePaletteKey.ts`](../../hooks/usePaletteKey.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)

## Imported by

- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](ShellTerminal.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`POLICY_VIOLATION`](#interface-POLICY_VIOLATION) | constant | ×2 | ×2 | WebSocket close code of a session the account may not open. | `src/frontend/features/editor/terminalSlot.ts:12` |
| [`TerminalHandle`](#interface-TerminalHandle) | interface | ×2 | ×3 | A running terminal whose host element survives React remounts. | `src/frontend/features/editor/terminalSlot.ts:15-22` |
| [`openWhenVisible`](#interface-openWhenVisible) | function | ×2 | ×2 | Open `xterm` in `host` once the host is visible: "hidden" while it is not, "opened" on the call that opened it, "open"… | `src/frontend/features/editor/terminalSlot.ts:29-41` |
| [`useTerminalSlot`](#interface-useTerminalSlot) | function | ×2 | ×2 | Show `terminal` in the returned slot: attached, focused, refit on resize and restyled with the theme. Keys stop at the… | `src/frontend/features/editor/terminalSlot.ts:48-77` |

<a id="interface-POLICY_VIOLATION"></a>

**`POLICY_VIOLATION`** · `src/frontend/features/editor/terminalSlot.ts:12` · constant · ×2 files · ×2 uses

```ts
export const POLICY_VIOLATION
```

WebSocket close code of a session the account may not open.

<a id="interface-TerminalHandle"></a>

**`TerminalHandle`** · `src/frontend/features/editor/terminalSlot.ts:15-22` · interface · ×2 files · ×3 uses

```ts
export interface TerminalHandle
```

A running terminal whose host element survives React remounts.

<a id="interface-openWhenVisible"></a>

**`openWhenVisible`** · `src/frontend/features/editor/terminalSlot.ts:29-41` · function · ×2 files · ×2 uses

```ts
export function openWhenVisible(xterm: Terminal, host: HTMLElement, Webgl: typeof WebglAddon): "hidden" | "opened" | "open"
```

Open `xterm` in `host` once the host is visible: "hidden" while it is not, "opened" on the call that opened it, "open" after.

xterm measures cells on open. Canvas cannot resolve CSS variables, so the app font is the computed one.

<a id="interface-useTerminalSlot"></a>

**`useTerminalSlot`** · `src/frontend/features/editor/terminalSlot.ts:48-77` · function · ×2 files · ×2 uses

```ts
export function useTerminalSlot(terminal: TerminalHandle | null, fitDelayMs?: number): RefObject<HTMLDivElement | null>
```

Show `terminal` in the returned slot: attached, focused, refit on resize and restyled with the theme. Keys stop at the slot, so app shortcuts never steal them.

With `fitDelayMs` it refits once the size has been quiet that long, else at once.
