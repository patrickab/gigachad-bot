# `packages/memory-store/ts/repo_map/visualize/client/sidebar.css`

Styles the explorer's sidebar: repository switcher, search button and file tree.

Consumes:
- Theme tokens of the page's shared stylesheet, which also lays the sidebar out as a column
- The `--sidebar-depth` each tree row sets inline, which gives its indent
- Class names from the markup sidebar.ts builds

Invariants:
- The tree scrolls by itself, as does a long switcher menu, never the whole sidebar: a row scrolled into view must not end up behind the header, and sidebar.ts restores the tree's own scroll position

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)
