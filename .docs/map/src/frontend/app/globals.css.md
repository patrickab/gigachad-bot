# `src/frontend/app/globals.css`

The app's global stylesheet: colour tokens for dark and light, glass mode, and the styling of shared surfaces.

Components take their colours from role tokens (named by purpose, such as ink for text and paper for the page), which this sheet fills per theme and exposes as Tailwind utilities. It also holds rules several features share or no single component owns, such as the highlighter blend and the tab switch animation; the look of one feature stands in a stylesheet beside its components.

Consumes:
- The colour palette and scheme of the shared chat UI package (`packages/chat-ui/src/palette.css`, `scheme.css`), imported by relative path
- The `light` and `glass` classes on `<html>`, set before hydration by the root layout's head script
- The font variables the root layout defines on `<html>`
- Attributes set by components: `data-phase` on tabs, `data-workspace-surface`, `data-chat-column` with `data-turn-key` and `data-turn-end`, `data-menu-popover`

Provides:
- Role colours, radii and fonts as Tailwind utilities, shadows as `--shadow-*` variables
- Glass mode: the plain `bg-paper`, `bg-surface`, `bg-surface-elevated`, `bg-overlay` and `bg-card` classes turn translucent and blur
- The stacking order of floating windows, the tab picker and dialogs as `--z-*` variables
- The `.ink-highlight` blend of highlighter ink, shared by PDF pages and canvases
- The console editor's line layout and line numbers, a CSS counter on each highlighted line

Invariants:
- Dark is the default and `.light` overrides it: a new role token needs a value in both blocks
- `--chart-grid` stays an opaque rgb value: Plotly cannot parse `color-mix()`, and its 3D scenes render translucent or oklch colours near-white
- The highlighted code layer and the textarea of the console editor wrap at the same width, so the textarea's scrollbar stays hidden
- The console editor's `<code>` stays a flex container: it drops the newlines between the line blocks, which would each take a row

Facts:
- Tailwind's default palette is wiped: a class such as `text-zinc-400` compiles to nothing
- The `dark:` variant is inverted: it applies everywhere except inside `.light`, which is what Streamdown's output needs
- Tailwind scans Streamdown's compiled output in `node_modules`; without those `@source` lines its utilities are not generated
- In glass mode the plain background classes, `chip-raised` and the turn cards blur; a variant or pseudo-element that must blur adds the `glass-blur-paper` utility itself
- `.light` sets `--shadow-sm` twice and the later, softer value wins over the palette's
- Off-screen conversation turns skip layout through `content-visibility`, except the end turn, which following the end must measure

## Directory

- [`src/frontend/app/`](../app.md)

## Imported by

- [`src/frontend/app/layout.tsx`](layout.tsx.md)
