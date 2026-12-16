# `src/frontend/features/editor/terminalSlot.ts`

?

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/terminalTheme.ts`](terminalTheme.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)

## Imported by

- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](ShellTerminal.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`POLICY_VIOLATION`](#interface-POLICY_VIOLATION) | constant | ×2 | ×2 | WebSocket close code of a session the account may not open. | `src/frontend/features/editor/terminalSlot.ts:11` |
| [`TerminalHandle`](#interface-TerminalHandle) | interface | ×2 | ×3 | A running terminal whose host element survives React remounts. | `src/frontend/features/editor/terminalSlot.ts:14-21` |
| [`openWhenVisible`](#interface-openWhenVisible) | function | ×2 | ×2 | Open `xterm` in `host` once the host is visible: "hidden" while it is not, "opened" on the call that opened it, "open"… | `src/frontend/features/editor/terminalSlot.ts:28-40` |
| [`useTerminalSlot`](#interface-useTerminalSlot) | function | ×2 | ×2 | Show `terminal` in the returned slot: attached, focused, refit on resize and restyled with the theme. Keys stop at the… | `src/frontend/features/editor/terminalSlot.ts:47-75` |

<a id="interface-POLICY_VIOLATION"></a>

**`POLICY_VIOLATION`** · `src/frontend/features/editor/terminalSlot.ts:11` · constant · ×2 files · ×2 uses

```ts
export const POLICY_VIOLATION
```

WebSocket close code of a session the account may not open.

<a id="interface-TerminalHandle"></a>

**`TerminalHandle`** · `src/frontend/features/editor/terminalSlot.ts:14-21` · interface · ×2 files · ×3 uses

```ts
export interface TerminalHandle
```

A running terminal whose host element survives React remounts.

<a id="interface-openWhenVisible"></a>

**`openWhenVisible`** · `src/frontend/features/editor/terminalSlot.ts:28-40` · function · ×2 files · ×2 uses

```ts
export function openWhenVisible(xterm: Terminal, host: HTMLElement, Webgl: typeof WebglAddon): "hidden" | "opened" | "open"
```

Open `xterm` in `host` once the host is visible: "hidden" while it is not, "opened" on the call that opened it, "open" after.

xterm measures cells on open. Canvas cannot resolve CSS variables, so the app font is the computed one.

<a id="interface-useTerminalSlot"></a>

**`useTerminalSlot`** · `src/frontend/features/editor/terminalSlot.ts:47-75` · function · ×2 files · ×2 uses

```ts
export function useTerminalSlot(terminal: TerminalHandle | null, fitDelayMs?: number): RefObject<HTMLDivElement | null>
```

Show `terminal` in the returned slot: attached, focused, refit on resize and restyled with the theme. Keys stop at the slot, so app shortcuts never steal them.

With `fitDelayMs` it refits once the size has been quiet that long, else at once.
