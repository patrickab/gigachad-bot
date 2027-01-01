# `src/frontend/app/globals.css`

The app's global stylesheet: colour tokens for dark and light, glass mode, and the styling of shared surfaces.

Components take their colours from role tokens (named by purpose, such as ink for text and paper for the page), which this sheet fills per theme and exposes as Tailwind utilities. It also holds rules several features share or no single component owns, such as the tab switch animation, the colours of marked text and the fading of surrounding content while a message is typed.

Consumes:
- The colour palette and scheme of `packages/chat-ui`
- The `light` and `glass` classes on `<html>`, set before hydration, and `data-custom-theme` and `data-accent` for the user's own theme
- The font variables and the highlighter opacity `--highlight-opacity` set by the root layout
- Attributes set by components, such as `data-phase` on tabs, `data-chat-column` and `data-typing` on the root
- The names of the CSS highlights that search hits, the find bar and commented passages register

Provides:
- Role colours, radii and fonts as Tailwind utilities, shadows as `--shadow-*` variables
- Glass mode: the plain background classes turn translucent and blur
- The stacking order of floating windows, the tab picker and dialogs as `--z-*` variables
- The tab switch dissolve, off under reduced motion
- The colours of search hits and commented passages
- The fade of top bar and sidebar content while a message is typed, sparing what needs the user
- The console editor's line layout and numbers

Invariants:
- Dark is the default and `.light` overrides it: a new role token needs a value in both blocks
- `--chart-grid` stays an opaque rgb value: Plotly cannot parse `color-mix()`
- The highlighted code layer and textarea of the console editor wrap at the same width
- A new highlight name needs its rule in both `@supports` branches of the marked text rules

Facts:
- Highlight rules hang on `<body>` alone where highlights inherit, as rules for every element cost much style work while cards scroll in; other browsers (per the comment WebKitGTK 2.54) get them on every element
- Tailwind's default palette is wiped: a class such as `text-zinc-400` compiles to nothing
- The `dark:` variant applies everywhere except inside `.light`, which Streamdown's output needs
- Tailwind scans Streamdown's compiled output through `@source` lines
- Off-screen conversation turns skip layout through `content-visibility`, except the end turn
- Glass blur is `none` without the `glass` class
- A `pre` looks like a card, except inside a code block (`.gc-code`) or the details of a tool call, which are cards themselves

## Directory

- [`src/frontend/app/`](../app.md)

## Imported by

- [`src/frontend/app/layout.tsx`](layout.tsx.md)
