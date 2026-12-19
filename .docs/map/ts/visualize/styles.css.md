# `ts/visualize/styles.css`

The viewer page's stylesheet with dark and light themes.

A system font stack only, so the page loads nothing from another origin.

Consumes:
- CSS variables --state-<state>-color set by client.ts from STATE_COLORS

Provides:
- Page styles for topbar, start page, index, graph panel, legend and reader
- Theme variables read by the canvas code (edge, label, background colours)

Invariants:
- `body[data-view]` selects the view: start hides .main and .graph-only elements; graph hides .start
- The state colours have one home, STATE_COLORS in client-lib.ts

Facts:
- Adapted from OpenWiki's styles.css (MIT)

## Directory

- [`ts/visualize/`](../visualize.md)
