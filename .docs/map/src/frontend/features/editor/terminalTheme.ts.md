# `src/frontend/features/editor/terminalTheme.ts`

Derives terminal colours and fonts from the app theme, for the Neovim and shell terminals.

Consumes:
- The app's paper and ink role colours and the active theme name
- The computed background of the element the terminal sits on, searched upwards to the first one that is not invisible
- The shared CSS colour to RGBA conversion of chat-ui, since role colours are OKLCH

Provides:
- Opaque background, text and cursor colours for xterm
- Whether the background is light, which Neovim gets as its background setting
- Light text for the shell in light mode, because its panel is black in both modes

Invariants:
- The element must be attached to the page with its final background, else the wrong colours are read

Facts:
- xterm takes only opaque colours, so a translucent colour loses its alpha here
- Local Nerd Fonts come first so icons from the user's Neovim config render, in the Mono variant that keeps them one cell wide

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/lib/palette.ts`](../../lib/palette.ts.md)
- [`src/frontend/packages/chat-ui/src/themeColors.ts`](../../packages/chat-ui/src/themeColors.ts.md)

## Imported by

- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](ShellTerminal.tsx.md)
- [`src/frontend/features/editor/terminalSlot.ts`](terminalSlot.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TERMINAL_FONT_SIZE`](#interface-TERMINAL_FONT_SIZE) | constant | ×2 | ×2 |  | `src/frontend/features/editor/terminalTheme.ts:10` |
| [`NERD_FONTS`](#interface-NERD_FONTS) | constant | ×1 | ×1 | Local Nerd Fonts first, so icons from the user's config render as in a terminal. "Mono" keeps icons one cell wide. | `src/frontend/features/editor/terminalTheme.ts:12` |
| [`shellTheme`](#interface-shellTheme) | function | ×1 | ×2 | Shell colors on the black panel background (`ShellTerminal`), with light ink in light mode too. | `src/frontend/features/editor/terminalTheme.ts:49-51` |
| [`terminalTheme`](#interface-terminalTheme) | function | ×1 | ×2 | Terminal colors of the app theme: the background `element` sits on, and the ink on it (`inkOverride` if given).… | `src/frontend/features/editor/terminalTheme.ts:32-43` |

<a id="interface-TERMINAL_FONT_SIZE"></a>

**`TERMINAL_FONT_SIZE`** · `src/frontend/features/editor/terminalTheme.ts:10` · constant · ×2 files · ×2 uses

```ts
export const TERMINAL_FONT_SIZE
```

<a id="interface-NERD_FONTS"></a>

**`NERD_FONTS`** · `src/frontend/features/editor/terminalTheme.ts:12` · constant · ×1 files · ×1 uses

```ts
export const NERD_FONTS
```

Local Nerd Fonts first, so icons from the user's config render as in a terminal. "Mono" keeps icons one cell wide.

<a id="interface-shellTheme"></a>

**`shellTheme`** · `src/frontend/features/editor/terminalTheme.ts:49-51` · function · ×1 files · ×2 uses

```ts
export function shellTheme(element: HTMLElement)
```

Shell colors on the black panel background (`ShellTerminal`), with light ink in light mode too.

<a id="interface-terminalTheme"></a>

**`terminalTheme`** · `src/frontend/features/editor/terminalTheme.ts:32-43` · function · ×1 files · ×2 uses

```ts
export function terminalTheme(element: HTMLElement, inkOverride?: Rgb)
```

Terminal colors of the app theme: the background `element` sits on, and the ink on it (`inkOverride` if given). `isLight` is what Neovim gets as 'background'.
