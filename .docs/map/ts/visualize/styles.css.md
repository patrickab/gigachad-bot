# `ts/visualize/styles.css`

The viewer page's base stylesheet: theme tokens, top bar, the three-column layout, start view, toast and load error.

What a panel draws inside its region lives in client/<panel>.css, which assets.ts appends after this file.

Consumes:
- CSS variables --state-<state>-color set by client.ts from STATE_COLORS
- Font faces prepended by assets.ts
- Classes .sidebar-collapsed, .wiki-closed, .dragging on #main and --wiki-width on #wiki-frame, set by client/shell.ts

Provides:
- Design tokens (custom properties) for dark and light themes
- Theme variables read by the canvas code: --graph-bg, --node-label, --imports-edge, --cluster-fill, --selected-ring
- Layout of #main: sidebar card (a column whose tree scrolls, see client/sidebar.css), canvas filling the rest, page-panel frame with splitter and close button; collapse and close ease the width

Invariants:
- `body[data-view]` selects the view: start hides .main and .graph-only elements; graph hides .start
- The state colours have one home, STATE_COLORS in client-lib.ts
- `.detail > *` stays here, before `.empty`, so empty messages keep max-width none
- The page panel's width limits live only here (--min-wiki-width, --min-canvas-width); shell.ts reads the rendered width back during a drag
- While #main has .dragging the canvas gets no pointer events and the frame no width transition
- Canvas variables are plain oklch() literals: the canvas cannot resolve var() or color-mix()

Facts:
- Adapted from OpenWiki's styles.css (MIT)

## Directory

- [`ts/visualize/`](../visualize.md)
