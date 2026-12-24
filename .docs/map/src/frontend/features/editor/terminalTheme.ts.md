# `src/frontend/features/editor/terminalTheme.ts`

Derives terminal colours and fonts from the app theme, for the Neovim and shell terminals.

Consumes:
- The app palette's paper and ink colours and the active theme name
- The computed background of the element the terminal sits on, searched upwards to the first one that is not fully transparent

Provides:
- Opaque background, text and cursor colours for xterm
- Whether the background is light, which Neovim gets as its background setting
- Light text for the shell in light mode, because its panel is black in both modes

Invariants:
- The element must be attached to the page with its final background, else the wrong colours are read

Facts:
- Colours pass through a canvas pixel, since xterm only takes opaque colours and the canvas resolves any CSS colour
- Local Nerd Fonts come first so icons from the user's Neovim config render, in the Mono variant that keeps them one cell wide

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/lib/palette.ts`](../../lib/palette.ts.md)

## Imported by

- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](ShellTerminal.tsx.md)
- [`src/frontend/features/editor/terminalSlot.ts`](terminalSlot.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TERMINAL_FONT_SIZE`](#interface-TERMINAL_FONT_SIZE) | constant | ×2 | ×2 |  | `src/frontend/features/editor/terminalTheme.ts:3` |
| [`NERD_FONTS`](#interface-NERD_FONTS) | constant | ×1 | ×1 | Local Nerd Fonts first, so icons from the user's config render as in a terminal. "Mono" keeps icons one cell wide. | `src/frontend/features/editor/terminalTheme.ts:5` |
| [`shellTheme`](#interface-shellTheme) | function | ×1 | ×2 | Shell colors on the black panel background (`ShellTerminal`), with light ink in light mode too. | `src/frontend/features/editor/terminalTheme.ts:44-46` |
| [`terminalTheme`](#interface-terminalTheme) | function | ×1 | ×2 | Terminal colors of the app theme: the background `element` sits on, and the ink on it (`inkOverride` if given).… | `src/frontend/features/editor/terminalTheme.ts:27-38` |

<a id="interface-TERMINAL_FONT_SIZE"></a>

**`TERMINAL_FONT_SIZE`** · `src/frontend/features/editor/terminalTheme.ts:3` · constant · ×2 files · ×2 uses

```ts
export const TERMINAL_FONT_SIZE
```

<a id="interface-NERD_FONTS"></a>

**`NERD_FONTS`** · `src/frontend/features/editor/terminalTheme.ts:5` · constant · ×1 files · ×1 uses

```ts
export const NERD_FONTS
```

Local Nerd Fonts first, so icons from the user's config render as in a terminal. "Mono" keeps icons one cell wide.

<a id="interface-shellTheme"></a>

**`shellTheme`** · `src/frontend/features/editor/terminalTheme.ts:44-46` · function · ×1 files · ×2 uses

```ts
export function shellTheme(element: HTMLElement)
```

Shell colors on the black panel background (`ShellTerminal`), with light ink in light mode too.

<a id="interface-terminalTheme"></a>

**`terminalTheme`** · `src/frontend/features/editor/terminalTheme.ts:27-38` · function · ×1 files · ×2 uses

```ts
export function terminalTheme(element: HTMLElement, inkOverride?: Rgb)
```

Terminal colors of the app theme: the background `element` sits on, and the ink on it (`inkOverride` if given). `isLight` is what Neovim gets as 'background'.
